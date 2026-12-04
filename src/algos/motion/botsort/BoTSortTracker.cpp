#include "BoTSortTracker.h"
#include "core/Association.h"
#include "core/FeatureMetric.h"

#include <algorithm>

namespace motrack
{

namespace
{

// Official BoT-SORT defaults (tools/track.py). The BoT-Sort specific gates are
// not exposed through TrackerConfig: the shared config only carries the
// thresholds every algorithm understands. TrackerConfig::track_thresh maps to
// the official track_high_thresh and high_thresh to new_track_thresh.
const float kLowDetThresh = 0.1f;        // track_low_thresh: lower dets are dropped
const float kProximityThresh = 0.5f;     // IoU distance above which a Re-ID match is rejected
const float kSmoothAlpha = 0.9f;         // EMA weight of the track embedding
const float kByteMatchThresh = 0.5f;     // second (low-score) stage gate
const float kUnconfirmedMatchThresh = 0.7f;

// fuse_score: IoU similarity scaled by the detection confidence.
std::vector<std::vector<float>> fuseScore(const std::vector<std::vector<float>>& iou_cost,
                                          const std::vector<STrackPtr>& dets)
{
    std::vector<std::vector<float>> cost = iou_cost;
    for (size_t i = 0; i < cost.size(); ++i)
    {
        for (size_t j = 0; j < cost[i].size(); ++j)
        {
            cost[i][j] = 1.0f - (1.0f - iou_cost[i][j]) * dets[j]->getObject().prob;
        }
    }
    return cost;
}

// min(fused IoU, appearance / 2), where the appearance term is rejected (1.0)
// when it exceeds appearance_thresh or when the pair is too far apart
// geometrically. The proximity mask uses the raw IoU distance, before
// fuse_score, exactly like the official implementation.
std::vector<std::vector<float>> fuseAppearance(const std::vector<std::vector<float>>& iou_cost,
                                               const std::vector<std::vector<float>>& fused_iou,
                                               const std::vector<STrackPtr>& tracks,
                                               const std::vector<STrackPtr>& dets,
                                               float appearance_thresh)
{
    const auto embedding = FeatureMetric::smoothCosineDistance(tracks, dets);
    std::vector<std::vector<float>> cost = fused_iou;
    for (size_t i = 0; i < cost.size(); ++i)
    {
        for (size_t j = 0; j < cost[i].size(); ++j)
        {
            float appearance = embedding[i][j] / 2.0f;
            if (appearance > appearance_thresh || iou_cost[i][j] > kProximityThresh)
            {
                appearance = 1.0f;
            }
            cost[i][j] = std::min(fused_iou[i][j], appearance);
        }
    }
    return cost;
}

std::vector<std::vector<float>> associationCost(const std::vector<STrackPtr>& tracks,
                                                const std::vector<STrackPtr>& dets,
                                                bool use_appearance,
                                                float appearance_thresh)
{
    const auto iou_cost = calcIouDistance(tracks, dets);
    auto cost = fuseScore(iou_cost, dets);
    if (use_appearance)
    {
        cost = fuseAppearance(iou_cost, cost, tracks, dets, appearance_thresh);
    }
    return cost;
}

void applyMatch(const STrackPtr& track, const STrackPtr& det, unsigned long long frame_id,
                bool with_feature, std::vector<STrackPtr>& activated,
                std::vector<STrackPtr>& refind)
{
    if (track->getSTrackState() == STrackState::Tracked)
    {
        track->update(*det, frame_id);
        activated.push_back(track);
    }
    else
    {
        track->reActivate(*det, frame_id);
        refind.push_back(track);
    }
    if (with_feature)
    {
        track->updateSmoothFeature(det->getObject().feature, kSmoothAlpha);
    }
}

} // namespace

void BoTSortTracker::setMotionCompensation(const Affine& affine)
{
    motion_ = affine;
    has_motion_ = true;
}

std::vector<STrackPtr> BoTSortTracker::update(const std::vector<Object>& objects)
{
    frame_id_++;

    // Detections below track_low_thresh are dropped outright; the rest are
    // split into the high-score pool and the low-score BYTE pool.
    const bool use_appearance = config_.feature_budget != 0;

    std::vector<STrackPtr> det_stracks;
    std::vector<STrackPtr> det_low_stracks;
    for (const auto& object : objects)
    {
        if (!isValidDetection(object) || object.prob <= kLowDetThresh)
        {
            continue;
        }
        auto strack = std::make_shared<STrack>(object);
        if (use_appearance)
        {
            strack->updateSmoothFeature(object.feature, kSmoothAlpha);
        }
        if (object.prob > config_.track_thresh)
        {
            det_stracks.push_back(strack);
        }
        else
        {
            det_low_stracks.push_back(strack);
        }
    }

    std::vector<STrackPtr> unconfirmed_stracks;
    std::vector<STrackPtr> active_stracks;
    for (const auto& track : tracked_stracks_)
    {
        if (track->isActivated())
        {
            active_stracks.push_back(track);
        }
        else
        {
            unconfirmed_stracks.push_back(track);
        }
    }

    std::vector<STrackPtr> strack_pool = jointStracks(active_stracks, lost_stracks_);
    for (auto& strack : strack_pool)
    {
        strack->predict();
    }

    // Camera motion is compensated after predict(): the affine maps last
    // frame's coordinates into the current frame. Unconfirmed tracks are not
    // predicted but still need the warp, exactly like the official tracker.
    if (has_motion_)
    {
        for (auto& strack : strack_pool)
        {
            strack->applyAffine(motion_);
        }
        for (auto& strack : unconfirmed_stracks)
        {
            strack->applyAffine(motion_);
        }
        has_motion_ = false;
    }

    std::vector<STrackPtr> activated_stracks;
    std::vector<STrackPtr> refind_stracks;
    std::vector<STrackPtr> lost_stracks_now;
    std::vector<STrackPtr> removed_stracks;

    // ---- stage 1: high-score detections, fused IoU + gated appearance ----
    std::vector<int> unmatched_det_idx;
    std::vector<STrackPtr> remain_tracked_stracks;
    {
        const auto cost = associationCost(strack_pool, det_stracks, use_appearance,
                                          config_.appearance_thresh);

        std::vector<std::vector<int>> matches_idx;
        std::vector<int> unmatched_track_idx;
        linearAssignment(cost, static_cast<int>(strack_pool.size()),
                         static_cast<int>(det_stracks.size()), config_.match_thresh,
                         matches_idx, unmatched_track_idx, unmatched_det_idx);

        for (const auto& match_idx : matches_idx)
        {
            applyMatch(strack_pool[match_idx[0]], det_stracks[match_idx[1]], frame_id_,
                       use_appearance, activated_stracks, refind_stracks);
        }

        // Only unmatched Tracked tracks take part in the low-score stage;
        // unmatched Lost tracks stay in the lost pool.
        for (const auto idx : unmatched_track_idx)
        {
            if (strack_pool[idx]->getSTrackState() == STrackState::Tracked)
            {
                remain_tracked_stracks.push_back(strack_pool[idx]);
            }
        }
    }

    // ---- stage 2 (BYTE): low-score detections, IoU only, no feature update ----
    {
        const auto cost = calcIouDistance(remain_tracked_stracks, det_low_stracks);

        std::vector<std::vector<int>> matches_idx;
        std::vector<int> unmatched_track_idx, unused_det_idx;
        linearAssignment(cost, static_cast<int>(remain_tracked_stracks.size()),
                         static_cast<int>(det_low_stracks.size()), kByteMatchThresh,
                         matches_idx, unmatched_track_idx, unused_det_idx);

        for (const auto& match_idx : matches_idx)
        {
            applyMatch(remain_tracked_stracks[match_idx[0]], det_low_stracks[match_idx[1]],
                       frame_id_, false, activated_stracks, refind_stracks);
        }

        for (const auto idx : unmatched_track_idx)
        {
            auto& track = remain_tracked_stracks[idx];
            if (track->getSTrackState() != STrackState::Lost)
            {
                track->markAsLost();
                lost_stracks_now.push_back(track);
            }
        }
    }

    // ---- unconfirmed tracks against the leftover high-score detections ----
    std::vector<STrackPtr> remain_det_stracks;
    remain_det_stracks.reserve(unmatched_det_idx.size());
    for (const auto idx : unmatched_det_idx)
    {
        remain_det_stracks.push_back(det_stracks[idx]);
    }

    {
        const auto cost = associationCost(unconfirmed_stracks, remain_det_stracks,
                                          use_appearance, config_.appearance_thresh);

        std::vector<std::vector<int>> matches_idx;
        std::vector<int> unmatched_track_idx, unmatched_det;
        linearAssignment(cost, static_cast<int>(unconfirmed_stracks.size()),
                         static_cast<int>(remain_det_stracks.size()), kUnconfirmedMatchThresh,
                         matches_idx, unmatched_track_idx, unmatched_det);

        for (const auto& match_idx : matches_idx)
        {
            applyMatch(unconfirmed_stracks[match_idx[0]], remain_det_stracks[match_idx[1]],
                       frame_id_, use_appearance, activated_stracks, refind_stracks);
        }

        for (const auto idx : unmatched_track_idx)
        {
            unconfirmed_stracks[idx]->markAsRemoved();
            removed_stracks.push_back(unconfirmed_stracks[idx]);
        }

        std::vector<STrackPtr> new_det_stracks;
        new_det_stracks.reserve(unmatched_det.size());
        for (const auto idx : unmatched_det)
        {
            new_det_stracks.push_back(remain_det_stracks[idx]);
        }
        remain_det_stracks = std::move(new_det_stracks);
    }

    // ---- new tracks ----
    for (const auto& track : remain_det_stracks)
    {
        if (track->getObject().prob < config_.high_thresh)
        {
            continue;
        }
        track->activate(frame_id_, nextTrackId());
        activated_stracks.push_back(track);
    }

    // ---- retire lost tracks older than max_age ----
    for (const auto& lost_strack : lost_stracks_)
    {
        if (frame_id_ - lost_strack->getFrameId() > config_.max_age)
        {
            lost_strack->markAsRemoved();
            removed_stracks.push_back(lost_strack);
        }
    }

    // ---- merge state ----
    std::vector<STrackPtr> still_tracked;
    still_tracked.reserve(tracked_stracks_.size());
    for (const auto& track : tracked_stracks_)
    {
        if (track->getSTrackState() == STrackState::Tracked)
        {
            still_tracked.push_back(track);
        }
    }

    tracked_stracks_ = jointStracks(still_tracked, activated_stracks);
    tracked_stracks_ = jointStracks(tracked_stracks_, refind_stracks);

    auto still_lost = subStracks(lost_stracks_, tracked_stracks_);
    still_lost = jointStracks(still_lost, lost_stracks_now);
    lost_stracks_ = subStracks(still_lost, removed_stracks);

    std::vector<STrackPtr> tracked_out, lost_out;
    removeDuplicateStracks(tracked_stracks_, lost_stracks_, tracked_out, lost_out);
    tracked_stracks_ = std::move(tracked_out);
    lost_stracks_ = std::move(lost_out);

    // The official tracker reports every tracked strack, including the ones
    // activated this frame, so there is no min_hits / isActivated gate here.
    return tracked_stracks_;
}

}
