#include "JDETracker.h"
#include "core/Association.h"
#include "core/FeatureMetric.h"

#include <utility>

namespace motrack
{

std::vector<STrackPtr> JDETracker::update(const std::vector<Object>& objects)
{
    frame_id_++;

    std::vector<STrackPtr> det_stracks;
    det_stracks.reserve(objects.size());
    for (const auto &object : objects)
    {
        if (!isValidDetection(object))
            continue;
        if (object.prob < config_.track_thresh)
            continue;
        det_stracks.push_back(std::make_shared<STrack>(object));
    }

    std::vector<STrackPtr> strack_pool = jointStracks(tracked_stracks_, lost_stracks_);
    for (auto &strack : strack_pool)
    {
        strack->predict();
    }

    // Single-shot fused association (JDE's one-pass design).
    const auto iou_cost = calcIouDistance(strack_pool, det_stracks);
    const auto appearance_cost = FeatureMetric::cosineDistance(strack_pool, det_stracks);
    const auto cost = FeatureMetric::fuseCost(iou_cost, appearance_cost,
                                              config_.lambda_weight, config_.appearance_thresh);

    std::vector<std::vector<int>> matches_idx;
    std::vector<int> unmatch_track_idx, unmatch_detection_idx;
    linearAssignment(cost, strack_pool.size(), det_stracks.size(), config_.match_thresh,
                     matches_idx, unmatch_track_idx, unmatch_detection_idx);

    std::vector<STrackPtr> current_tracked_stracks;
    std::vector<STrackPtr> refind_stracks;
    std::vector<STrackPtr> current_lost_stracks;
    std::vector<bool> det_taken(det_stracks.size(), false);
    std::vector<bool> track_done(strack_pool.size(), false);

    for (const auto &match_idx : matches_idx)
    {
        const auto track = strack_pool[match_idx[0]];
        const auto det = det_stracks[match_idx[1]];
        track_done[match_idx[0]] = true;
        det_taken[match_idx[1]] = true;
        if (track->getSTrackState() == STrackState::Tracked)
        {
            track->update(*det, frame_id_);
        }
        else
        {
            track->reActivate(*det, frame_id_);
            refind_stracks.push_back(track);
        }
        track->addFeature(det->getObject().feature, config_.feature_budget);
        current_tracked_stracks.push_back(track);
    }

    // Fallback for pairs the fused pass could not judge: cosineDistance reports
    // 1.0 when either side carries no embedding, and fuseCost gates that out
    // exactly like a dissimilar pair. Without this round a caller that supplies
    // no Re-ID features would get a brand-new track per detection per frame.
    // Pairs that do have embeddings stay gated, so the appearance gate keeps
    // its full strength on a real JDE pipeline.
    {
        std::vector<size_t> round_tracks, round_dets;
        for (size_t i = 0; i < strack_pool.size(); ++i)
        {
            if (!track_done[i]) round_tracks.push_back(i);
        }
        for (size_t j = 0; j < det_stracks.size(); ++j)
        {
            if (!det_taken[j]) round_dets.push_back(j);
        }

        if (!round_tracks.empty() && !round_dets.empty())
        {
            std::vector<std::vector<float>> round_cost(round_tracks.size(),
                                                       std::vector<float>(round_dets.size(), 1.0f));
            for (size_t a = 0; a < round_tracks.size(); ++a)
            {
                const size_t ti = round_tracks[a];
                for (size_t b = 0; b < round_dets.size(); ++b)
                {
                    const size_t dj = round_dets[b];
                    const bool has_appearance = !strack_pool[ti]->features().empty() &&
                                                !det_stracks[dj]->getObject().feature.empty();
                    round_cost[a][b] = has_appearance ? 1.0f : iou_cost[ti][dj];
                }
            }

            std::vector<std::vector<int>> fallback_matches;
            std::vector<int> fallback_unmatch_tracks, fallback_unmatch_dets;
            linearAssignment(round_cost, round_tracks.size(), round_dets.size(),
                             config_.match_thresh, fallback_matches,
                             fallback_unmatch_tracks, fallback_unmatch_dets);

            for (const auto &match_idx : fallback_matches)
            {
                const size_t ti = round_tracks[match_idx[0]];
                const size_t dj = round_dets[match_idx[1]];
                track_done[ti] = true;
                det_taken[dj] = true;

                const auto track = strack_pool[ti];
                const auto det = det_stracks[dj];
                if (track->getSTrackState() == STrackState::Tracked)
                {
                    track->update(*det, frame_id_);
                }
                else
                {
                    track->reActivate(*det, frame_id_);
                    refind_stracks.push_back(track);
                }
                track->addFeature(det->getObject().feature, config_.feature_budget);
                current_tracked_stracks.push_back(track);
            }
        }
    }

    // Unmatched tracks -> lost pool.
    for (size_t i = 0; i < strack_pool.size(); ++i)
    {
        if (track_done[i])
        {
            continue;
        }
        const auto track = strack_pool[i];
        if (track->getSTrackState() == STrackState::Tracked)
        {
            track->markAsLost();
            current_lost_stracks.push_back(track);
        }
    }

    // Unmatched detections: confidence-gated initialization. Only detections
    // above high_thresh seed new tracks; weaker boxes are discarded (they are
    // more likely false positives since JDE has no low-score rescue pass).
    for (size_t j = 0; j < det_stracks.size(); ++j)
    {
        if (det_taken[j])
        {
            continue;
        }
        const auto track = det_stracks[j];
        if (track->getObject().prob < config_.high_thresh)
        {
            continue;
        }
        track->activate(frame_id_, nextTrackId());
        track->addFeature(track->getObject().feature, config_.feature_budget);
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

    // Only confirmed tracks are reported; a track activated after the first
    // frame stays internal until its first match.
    std::vector<STrackPtr> output_stracks;
    output_stracks.reserve(tracked_stracks_.size());
    for (const auto &track : tracked_stracks_)
    {
        if (track->isActivated())
        {
            output_stracks.push_back(track);
        }
    }

    return output_stracks;
}

}
