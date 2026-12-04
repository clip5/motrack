#include "HybridSortTracker.h"
#include "core/Association.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace motrack
{

namespace
{

// Official Hybrid-SORT defaults (tools/eval_mot.py / exps/example/mot). They
// are not exposed through TrackerConfig: the shared config only carries the
// thresholds every algorithm understands.
const float kPi = 3.14159265358979323846f;
const float kInertia = 0.05f;        // weight of the Robust OCM term
const unsigned int kDeltaT = 3;      // observation gap used for the velocity cues
const float kTcmFirstWeight = 1.0f;  // MOT17/MOT20 default, DanceTrack uses 1.5
const float kTcmByteWeight = 1.0f;
const float kLowDetThresh = 0.1f;    // BYTE stage lower bound

float clip(float value, float low, float high)
{
    return std::min(high, std::max(low, value));
}

float boxIou(const Rect& a, const Rect& b)
{
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);
    const float w = std::max(0.0f, x2 - x1);
    const float h = std::max(0.0f, y2 - y1);
    const float inter = w * h;
    const float uni = a.width * a.height + b.width * b.height - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

// Height-Modulated IoU: IoU scaled by the vertical overlap ratio. Two boxes at
// the same horizontal position but different scale get a much lower score than
// their IoU suggests, which is the cue Hybrid-SORT relies on to survive camera
// motion and scale changes. Deliberately not clamped: a pair without vertical
// overlap scores negative and is rejected by the HMIoU threshold.
float heightModulatedIou(const Rect& a, const Rect& b)
{
    const float top = std::max(a.y, b.y);
    const float bottom = std::min(a.y + a.height, b.y + b.height);
    const float min_top = std::min(a.y, b.y);
    const float max_bottom = std::max(a.y + a.height, b.y + b.height);
    const float span = max_bottom - min_top;
    if (span <= 0.0f)
    {
        return 0.0f;
    }
    return (bottom - top) / span * boxIou(a, b);
}

// Robust OCM: sum over the four corners of the angle between the track's
// accumulated corner velocity and the direction from its delta_t-ago observation
// to the candidate detection, mapped to [0, 1] and scaled by the detection
// score. A track without an observation contributes nothing.
float cornerAngleCost(const STrackPtr& track, const Rect& det, const Object* previous_obs)
{
    if (previous_obs == nullptr)
    {
        return 0.0f;
    }

    float fx[4], fy[4], tx[4], ty[4];
    boxCorners(previous_obs->rect, fx, fy);
    boxCorners(det, tx, ty);

    const STrack::WeakCues& cues = track->weakCues();
    float total = 0.0f;
    for (int c = 0; c < 4; ++c)
    {
        const float dx = tx[c] - fx[c];
        const float dy = ty[c] - fy[c];
        const float norm = std::sqrt(dx * dx + dy * dy) + 1e-6f;
        const float cos_sim = clip((cues.corner_velocity[c][0] * dx + cues.corner_velocity[c][1] * dy) / norm,
                                   -1.0f, 1.0f);
        total += (kPi / 2.0f - std::fabs(std::acos(cos_sim))) / kPi;
    }
    return total * kInertia;
}

// TCM: the tracklet's predicted detection confidence. Used in the first stage.
float kalmanScore(const STrackPtr& track, float track_thresh)
{
    return clip(track->weakCues().confidence, track_thresh, 1.0f);
}

// TCM for the BYTE stage: linear extrapolation of the last two observed scores.
float simpleScore(const STrackPtr& track, float track_thresh)
{
    const STrack::WeakCues& cues = track->weakCues();
    if (!cues.has_previous_score)
    {
        return clip(cues.last_score, kLowDetThresh, track_thresh);
    }
    return clip(cues.last_score - (cues.previous_score - cues.last_score), kLowDetThresh, track_thresh);
}

void applyMatch(const STrackPtr& track, const STrackPtr& det, unsigned long long frame_id,
                std::vector<STrackPtr>& tracked, std::vector<STrackPtr>& refind)
{
    if (track->getSTrackState() == STrackState::Lost)
    {
        track->reActivate(*det, frame_id);
        refind.push_back(track);
    }
    else
    {
        track->update(*det, frame_id);
        tracked.push_back(track);
    }
    track->updateWeakCues(det->getObject(), kDeltaT);
    track->recordObservation(det->getObject());
}

} // namespace

std::vector<STrackPtr> HybridSortTracker::update(const std::vector<Object>& objects)
{
    frame_id_++;

    // det_thresh splits the detections: above it they can seed tracks, between
    // it and kLowDetThresh they only take part in the BYTE stage.
    std::vector<STrackPtr> det_stracks, det_low_stracks;
    for (const auto& object : objects)
    {
        if (!isValidDetection(object))
        {
            continue;
        }
        if (object.prob > config_.track_thresh)
        {
            det_stracks.push_back(std::make_shared<STrack>(object));
        }
        else if (object.prob > kLowDetThresh)
        {
            det_low_stracks.push_back(std::make_shared<STrack>(object));
        }
    }

    std::vector<STrackPtr> strack_pool = jointStracks(tracked_stracks_, lost_stracks_);
    for (auto& strack : strack_pool)
    {
        strack->predict();
        strack->predictWeakCues();
    }

    // Hybrid-SORT gates on the similarity (HMIoU >= iou_threshold), the other
    // algorithms in this library gate on the cost (1 - IoU <= match_thresh).
    const float iou_threshold = 1.0f - config_.match_thresh;

    std::vector<STrackPtr> current_tracked_stracks;
    std::vector<STrackPtr> refind_stracks;
    std::vector<STrackPtr> current_lost_stracks;

    // ---- stage 1: high-score detections against the whole pool ----
    std::vector<int> unmatched_track_idx, unmatched_det_idx;
    if (!strack_pool.empty() && !det_stracks.empty())
    {
        const size_t n_t = strack_pool.size();
        const size_t n_d = det_stracks.size();
        std::vector<std::vector<float>> hmiou(n_t, std::vector<float>(n_d, 0.0f));
        std::vector<std::vector<float>> cost(n_t, std::vector<float>(n_d, 0.0f));
        for (size_t t = 0; t < n_t; ++t)
        {
            const Object* previous_obs = strack_pool[t]->kPreviousObservation(frame_id_, kDeltaT);
            const float track_score = kalmanScore(strack_pool[t], config_.track_thresh);
            for (size_t d = 0; d < n_d; ++d)
            {
                const Object& det = det_stracks[d]->getObject();
                const float similarity = heightModulatedIou(strack_pool[t]->getObject().rect, det.rect);
                const float angle = cornerAngleCost(strack_pool[t], det.rect, previous_obs) * det.prob;
                const float score_dif = std::fabs(det.prob - track_score);
                hmiou[t][d] = similarity;
                cost[t][d] = 1.0f - (similarity + angle - score_dif * kTcmFirstWeight);
            }
        }

        std::vector<std::vector<int>> matches_idx;
        linearAssignment(cost, static_cast<int>(n_t), static_cast<int>(n_d),
                         std::numeric_limits<float>::max(), matches_idx, unmatched_track_idx,
                         unmatched_det_idx);

        // The assignment is unconstrained; pairs below the HMIoU gate are pushed
        // back into the unmatched sets so the later stages can still use them.
        for (const auto& match_idx : matches_idx)
        {
            if (hmiou[match_idx[0]][match_idx[1]] < iou_threshold)
            {
                unmatched_track_idx.push_back(match_idx[0]);
                unmatched_det_idx.push_back(match_idx[1]);
                continue;
            }
            applyMatch(strack_pool[match_idx[0]], det_stracks[match_idx[1]], frame_id_,
                       current_tracked_stracks, refind_stracks);
        }
    }
    else
    {
        for (size_t t = 0; t < strack_pool.size(); ++t)
        {
            unmatched_track_idx.push_back(static_cast<int>(t));
        }
        for (size_t d = 0; d < det_stracks.size(); ++d)
        {
            unmatched_det_idx.push_back(static_cast<int>(d));
        }
    }

    // ---- stage 2 (BYTE): low-score detections against the leftover tracks ----
    if (!unmatched_track_idx.empty() && !det_low_stracks.empty())
    {
        const size_t n_t = unmatched_track_idx.size();
        const size_t n_d = det_low_stracks.size();
        std::vector<std::vector<float>> score(n_t, std::vector<float>(n_d, 0.0f));
        std::vector<std::vector<float>> cost(n_t, std::vector<float>(n_d, 0.0f));
        for (size_t t = 0; t < n_t; ++t)
        {
            const STrackPtr& track = strack_pool[unmatched_track_idx[t]];
            const float track_score = simpleScore(track, config_.track_thresh);
            for (size_t d = 0; d < n_d; ++d)
            {
                const Object& det = det_low_stracks[d]->getObject();
                score[t][d] = heightModulatedIou(track->getObject().rect, det.rect) -
                              std::fabs(det.prob - track_score) * kTcmByteWeight;
                cost[t][d] = 1.0f - score[t][d];
            }
        }

        std::vector<std::vector<int>> matches_idx;
        std::vector<int> unused_tracks, unused_dets;
        linearAssignment(cost, static_cast<int>(n_t), static_cast<int>(n_d),
                         std::numeric_limits<float>::max(), matches_idx, unused_tracks, unused_dets);

        std::vector<bool> track_taken(n_t, false);
        for (const auto& match_idx : matches_idx)
        {
            if (score[match_idx[0]][match_idx[1]] < iou_threshold)
            {
                continue;
            }
            track_taken[match_idx[0]] = true;
            applyMatch(strack_pool[unmatched_track_idx[match_idx[0]]],
                       det_low_stracks[match_idx[1]], frame_id_, current_tracked_stracks,
                       refind_stracks);
        }

        std::vector<int> remaining;
        for (size_t t = 0; t < n_t; ++t)
        {
            if (!track_taken[t])
            {
                remaining.push_back(unmatched_track_idx[t]);
            }
        }
        unmatched_track_idx = remaining;
    }

    // ---- stage 3 (OCR): leftover detections against the last observed boxes ----
    if (!unmatched_track_idx.empty() && !unmatched_det_idx.empty())
    {
        const size_t n_t = unmatched_track_idx.size();
        const size_t n_d = unmatched_det_idx.size();
        std::vector<std::vector<float>> similarity(n_t, std::vector<float>(n_d, 0.0f));
        std::vector<std::vector<float>> cost(n_t, std::vector<float>(n_d, 0.0f));
        for (size_t t = 0; t < n_t; ++t)
        {
            const Rect& observed = strack_pool[unmatched_track_idx[t]]->lastObservation();
            for (size_t d = 0; d < n_d; ++d)
            {
                const Object& det = det_stracks[unmatched_det_idx[d]]->getObject();
                similarity[t][d] = heightModulatedIou(observed, det.rect);
                cost[t][d] = 1.0f - similarity[t][d];
            }
        }

        std::vector<std::vector<int>> matches_idx;
        std::vector<int> unused_tracks, unused_dets;
        linearAssignment(cost, static_cast<int>(n_t), static_cast<int>(n_d),
                         std::numeric_limits<float>::max(), matches_idx, unused_tracks, unused_dets);

        std::vector<bool> track_taken(n_t, false);
        std::vector<bool> det_taken(n_d, false);
        for (const auto& match_idx : matches_idx)
        {
            if (similarity[match_idx[0]][match_idx[1]] < iou_threshold)
            {
                continue;
            }
            track_taken[match_idx[0]] = true;
            det_taken[match_idx[1]] = true;
            applyMatch(strack_pool[unmatched_track_idx[match_idx[0]]],
                       det_stracks[unmatched_det_idx[match_idx[1]]], frame_id_,
                       current_tracked_stracks, refind_stracks);
        }

        std::vector<int> remaining_tracks, remaining_dets;
        for (size_t t = 0; t < n_t; ++t)
        {
            if (!track_taken[t])
            {
                remaining_tracks.push_back(unmatched_track_idx[t]);
            }
        }
        for (size_t d = 0; d < n_d; ++d)
        {
            if (!det_taken[d])
            {
                remaining_dets.push_back(unmatched_det_idx[d]);
            }
        }
        unmatched_track_idx = remaining_tracks;
        unmatched_det_idx = remaining_dets;
    }

    // Tracks that survived every stage keep drifting in the lost pool.
    for (const auto idx : unmatched_track_idx)
    {
        const auto& track = strack_pool[idx];
        if (track->getSTrackState() == STrackState::Tracked)
        {
            track->markAsLost();
            current_lost_stracks.push_back(track);
        }
    }

    for (const auto idx : unmatched_det_idx)
    {
        const auto& track = det_stracks[idx];
        track->activate(frame_id_, nextTrackId());
        current_tracked_stracks.push_back(track);
    }

    // Retire lost tracks older than max_age.
    std::vector<STrackPtr> removed_stracks;
    for (const auto& lost_strack : lost_stracks_)
    {
        if (frame_id_ - lost_strack->getFrameId() > config_.max_age)
        {
            lost_strack->markAsRemoved();
            removed_stracks.push_back(lost_strack);
        }
    }

    tracked_stracks_ = jointStracks(current_tracked_stracks, refind_stracks);
    auto still_lost = subStracks(lost_stracks_, tracked_stracks_);
    still_lost = jointStracks(still_lost, current_lost_stracks);
    lost_stracks_ = subStracks(still_lost, removed_stracks);

    // min_hits gate: everything in tracked_stracks_ was matched or activated
    // this frame, so no separate time_since_update check is needed.
    std::vector<STrackPtr> output_stracks;
    output_stracks.reserve(tracked_stracks_.size());
    for (const auto& track : tracked_stracks_)
    {
        if (track->hitStreak() >= config_.min_hits || frame_id_ <= config_.min_hits)
        {
            output_stracks.push_back(track);
        }
    }

    return output_stracks;
}

}
