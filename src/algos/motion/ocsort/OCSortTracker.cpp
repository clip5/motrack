#include "OCSortTracker.h"
#include "core/Association.h"

#include <cmath>
#include <utility>

namespace motrack
{

namespace
{

// Observation-Centric Momentum: penalize candidate pairs where the direction
// from the track's last observation to the candidate detection disagrees with
// the direction between the track's last two observations. Cost is the angle
// between the two vectors mapped to [0, 1], 0 = same direction.
float momentumCost(const STrackPtr& track, const STrackPtr& det)
{
    const Rect& base = track->lastObservation();
    const Rect& cand = det->getObject().rect;

    const float vxc = cand.x + cand.width / 2 - (base.x + base.width / 2);
    const float vyc = cand.y + cand.height / 2 - (base.y + base.height / 2);
    const float norm_c = std::sqrt(vxc * vxc + vyc * vyc);

    const float prev_vx = track->momentumX();
    const float prev_vy = track->momentumY();
    const float norm_p = std::sqrt(prev_vx * prev_vx + prev_vy * prev_vy);

    if (norm_c <= 1e-6f || norm_p <= 1e-6f)
    {
        return 0.0f;
    }

    const float cos_sim = std::min(1.0f, std::max(-1.0f, (vxc * prev_vx + vyc * prev_vy) / (norm_c * norm_p)));
    return (1.0f - cos_sim) * 0.5f;
}

} // namespace

std::vector<STrackPtr> OCSortTracker::update(const std::vector<Object>& objects)
{
    frame_id_++;

    // Build detection candidates (OC-SORT is motion-only: features ignored).
    std::vector<STrackPtr> det_stracks;
    det_stracks.reserve(objects.size());
    for (const auto &object : objects)
    {
        if (object.rect.width <= 0 || object.rect.height <= 0)
            continue;
        if (object.prob < config_.track_thresh)
            continue;
        det_stracks.push_back(std::make_shared<STrack>(object));
    }

    // ORT: keep lost tracks in the association pool until max_age.
    std::vector<STrackPtr> strack_pool = jointStracks(tracked_stracks_, lost_stracks_);
    for (auto &strack : strack_pool)
    {
        strack->predict();
    }

    // Cost matrix: IoU distance blended with the OCM momentum term.
    const auto iou_cost = calcIouDistance(strack_pool, det_stracks);
    std::vector<std::vector<float>> cost = iou_cost;
    for (size_t i = 0; i < strack_pool.size(); ++i)
    {
        for (size_t j = 0; j < det_stracks.size(); ++j)
        {
            cost[i][j] = std::min(1.0f, iou_cost[i][j] + 0.2f * momentumCost(strack_pool[i], det_stracks[j]));
        }
    }

    std::vector<std::vector<int>> matches_idx;
    std::vector<int> unmatch_track_idx, unmatch_detection_idx;
    linearAssignment(cost, strack_pool.size(), det_stracks.size(), config_.match_thresh,
                     matches_idx, unmatch_track_idx, unmatch_detection_idx);

    std::vector<STrackPtr> current_tracked_stracks;
    std::vector<STrackPtr> refind_stracks;
    std::vector<STrackPtr> current_lost_stracks;

    for (const auto &match_idx : matches_idx)
    {
        const auto track = strack_pool[match_idx[0]];
        const auto det = det_stracks[match_idx[1]];

        // OCR: a track re-found after a long blackout re-updates its motion
        // model against the fresh observation instead of trusting the
        // drifted virtual trajectory.
        const bool was_lost = track->getSTrackState() == STrackState::Lost;
        if (was_lost)
        {
            track->reActivate(*det, frame_id_);
            refind_stracks.push_back(track);
        }
        else
        {
            track->update(*det, frame_id_);
        }
        // Record the observed motion direction for the next OCM round.
        track->recordMomentum(det->getObject().rect);
        current_tracked_stracks.push_back(track);
    }

    // Unmatched tracks: mark lost (they stay in the pool for ORT).
    for (const auto &unmatch_idx : unmatch_track_idx)
    {
        const auto track = strack_pool[unmatch_idx];
        if (track->getSTrackState() == STrackState::Tracked)
        {
            track->markAsLost();
            current_lost_stracks.push_back(track);
        }
    }

    // Unmatched detections seed new tracks. activate() seeds lastObservation(),
    // so a brand-new track has no momentum until its second observation.
    for (const auto &unmatch_idx : unmatch_detection_idx)
    {
        const auto track = det_stracks[unmatch_idx];
        track->activate(frame_id_, nextTrackId());
        current_tracked_stracks.push_back(track);
    }

    // Retire lost tracks older than max_age.
    std::vector<STrackPtr> removed_stracks;
    for (const auto &lost_strack : lost_stracks_)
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

    // min_hits gate: a track is only reported once it has been matched for
    // min_hits consecutive frames. Everything in tracked_stracks_ was matched
    // this frame, so no separate time_since_update check is needed.
    std::vector<STrackPtr> output_stracks;
    output_stracks.reserve(tracked_stracks_.size());
    for (const auto &track : tracked_stracks_)
    {
        if (track->hitStreak() >= config_.min_hits || frame_id_ <= config_.min_hits)
        {
            output_stracks.push_back(track);
        }
    }

    return output_stracks;
}

}
