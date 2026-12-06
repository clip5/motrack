#include "BoostTrackTracker.h"
#include "core/Association.h"
#include "core/FeatureMetric.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace motrack
{

namespace
{

// Official BoostTrack defaults (default_settings.py, MOT17). Only the
// thresholds TrackerConfig already carries are read from the config; the
// fusion weights and boost coefficients stay here.
const float kLambdaIou = 0.5f;
const float kLambdaMhd = 0.25f;
const float kLambdaShape = 0.25f;
const float kEmbAlphaFixed = 0.95f;

// 99% quantile of the chi-square distribution with 4 degrees of freedom.
const float kMahalanobisLimit = 13.2767f;

// DLO boost coefficients.
const float kSoftBoostAlpha = 0.65f;
const float kVaryingThresholdStart = 0.95f;
const float kVaryingThresholdEnd = 0.8f;
const float kVaryingThresholdStep = (kVaryingThresholdStart - kVaryingThresholdEnd) / 20.0f;

// DUO boost: detections closer to each other than this are treated as one
// cluster, and only the most confident member of a cluster is boosted.
const float kDuoIouLimit = 0.3f;

// Official get_confidence: a young tracklet is trusted less, and so is one that
// has been coasting. Both decay geometrically.
float trackConfidence(const STrack& track, unsigned long long frame_id)
{
    const float coef = 0.9f;
    const unsigned long long warmup = 7;
    const unsigned long long age = frame_id - track.getStartFrameId();
    if (age < warmup)
    {
        return std::pow(coef, static_cast<float>(warmup - age));
    }
    const unsigned long long since_update = frame_id - track.getFrameId();
    return std::pow(coef, since_update > 0 ? static_cast<float>(since_update - 1) : 0.0f);
}

// BoostTrack's shape similarity. The released default (s_sim_corr = False)
// divides *both* terms by max(det_width, track_width); the corrected variant
// shipped behind a flag uses max(det_height, track_height) for the second one.
float shapeSimilarity(const Rect& track, const Rect& det)
{
    const float width_scale = std::max(det.width, track.width);
    const float width_term = std::fabs(det.width - track.width) / width_scale;
    const float height_term = std::fabs(det.height - track.height) / width_scale;
    return std::exp(-(width_term + height_term));
}

// Squared Mahalanobis distance -> per-track softmax over the detections, after
// clipping at the chi-square limit. Entries beyond the limit become 0.
std::vector<std::vector<float>> mahalanobisSimilarity(
    const std::vector<std::vector<float>>& distance)
{
    std::vector<std::vector<float>> similarity(
        distance.size(), std::vector<float>(distance.empty() ? 0 : distance[0].size(), 0.0f));

    for (size_t i = 0; i < distance.size(); ++i)
    {
        std::vector<float> weights(distance[i].size(), 0.0f);
        float sum = 0.0f;
        for (size_t j = 0; j < distance[i].size(); ++j)
        {
            const float clipped = std::min(distance[i][j], kMahalanobisLimit);
            weights[j] = std::exp(kMahalanobisLimit - clipped);
            sum += weights[j];
        }
        if (sum <= 0.0f)
        {
            continue;
        }
        for (size_t j = 0; j < distance[i].size(); ++j)
        {
            if (distance[i][j] <= kMahalanobisLimit)
            {
                similarity[i][j] = weights[j] / sum;
            }
        }
    }
    return similarity;
}

// Soft BIoU (BoostTrack++): both boxes are inflated by the *track's* lack of
// confidence, so a young or coasting tracklet accepts a looser match.
std::vector<std::vector<float>> softBiouMatrix(const std::vector<STrackPtr>& tracks,
                                              const std::vector<STrackPtr>& dets,
                                              const std::vector<float>& track_confidence)
{
    const float kDetGrow = 0.25f;
    const float kTrackGrow = 0.5f;

    std::vector<std::vector<float>> similarity(tracks.size(),
                                               std::vector<float>(dets.size(), 0.0f));
    for (size_t i = 0; i < tracks.size(); ++i)
    {
        const Rect& track = tracks[i]->getObject().rect;
        const float slack = 1.0f - track_confidence[i];
        const float track_grow = slack * kTrackGrow;
        const float tx1 = track.x - track.width * track_grow;
        const float ty1 = track.y - track.height * track_grow;
        const float tx2 = track.x + track.width * (1.0f + track_grow);
        const float ty2 = track.y + track.height * (1.0f + track_grow);

        for (size_t j = 0; j < dets.size(); ++j)
        {
            const Rect& det = dets[j]->getObject().rect;
            const float det_grow = slack * kDetGrow;
            const float dx1 = det.x - det.width * det_grow;
            const float dy1 = det.y - det.height * det_grow;
            const float dx2 = det.x + det.width * (1.0f + det_grow);
            const float dy2 = det.y + det.height * (1.0f + det_grow);

            const float left = std::max(dx1, tx1);
            const float top = std::max(dy1, ty1);
            const float right = std::min(dx2, tx2);
            const float bottom = std::min(dy2, ty2);
            const float inter = std::max(0.0f, right - left) * std::max(0.0f, bottom - top);
            const float area_det = (dx2 - dx1) * (dy2 - dy1);
            const float area_track = (tx2 - tx1) * (ty2 - ty1);
            similarity[i][j] = inter / (area_det + area_track - inter);
        }
    }
    return similarity;
}

// Embedding EMA weight: alpha_fixed_emb at full detector confidence, rising to
// 1 as the confidence drops to det_thresh.
float embeddingAlpha(float prob, float det_thresh)
{
    const float trust = (prob - det_thresh) / std::max(1.0f - det_thresh, 1e-6f);
    return kEmbAlphaFixed + (1.0f - kEmbAlphaFixed) * (1.0f - trust);
}

} // namespace

void BoostTrackTracker::setMotionCompensation(const Affine& affine)
{
    motion_ = affine;
    has_motion_ = true;
}

void BoostTrackTracker::dloConfidenceBoost(std::vector<Object>& dets,
                                           const std::vector<STrackPtr>& det_geometry,
                                           const std::vector<float>& track_confidence) const
{
    if (trackers_.empty() || dets.empty())
    {
        return;
    }

    const auto soft_biou = softBiouMatrix(trackers_, det_geometry, track_confidence);
    const auto mahalanobis =
        mahalanobisSimilarity(calcMahalanobisDistance(trackers_, det_geometry));

    // Rich similarity: mean of the Mahalanobis, shape and soft-BIoU cues.
    std::vector<std::vector<float>> similarity(soft_biou.size(),
                                               std::vector<float>(soft_biou[0].size(), 0.0f));
    for (size_t i = 0; i < soft_biou.size(); ++i)
    {
        const Rect& track = trackers_[i]->getObject().rect;
        for (size_t j = 0; j < soft_biou[i].size(); ++j)
        {
            similarity[i][j] = (mahalanobis[i][j] +
                                shapeSimilarity(track, det_geometry[j]->getObject().rect) +
                                soft_biou[i][j]) / 3.0f;
        }
    }

    // Soft boost: blend the detector score towards the best tracklet agreement
    // instead of replacing it outright.
    for (size_t j = 0; j < dets.size(); ++j)
    {
        float best = 0.0f;
        for (size_t i = 0; i < similarity.size(); ++i)
        {
            best = std::max(best, similarity[i][j]);
        }
        dets[j].prob = std::max(dets[j].prob,
                                kSoftBoostAlpha * dets[j].prob +
                                    (1.0f - kSoftBoostAlpha) * std::pow(best, 1.5f));
    }

    // Varying threshold: the longer a tracklet has been coasting, the looser
    // the similarity it must reach for its detection to be rescued.
    for (size_t j = 0; j < dets.size(); ++j)
    {
        for (size_t i = 0; i < similarity.size(); ++i)
        {
            const unsigned long long since_update = frame_id_ - trackers_[i]->getFrameId();
            const float coasting = since_update > 0 ? static_cast<float>(since_update - 1) : 0.0f;
            const float limit = std::max(kVaryingThresholdStart - coasting * kVaryingThresholdStep,
                                         kVaryingThresholdEnd);
            if (similarity[i][j] > limit)
            {
                dets[j].prob = std::max(dets[j].prob, config_.track_thresh + 1e-5f);
                break;
            }
        }
    }
}

void BoostTrackTracker::duoConfidenceBoost(std::vector<Object>& dets,
                                           const std::vector<STrackPtr>& det_geometry) const
{
    if (frame_id_ <= 1 || trackers_.empty() || dets.empty())
    {
        return;
    }

    const auto distance = calcMahalanobisDistance(trackers_, det_geometry);

    // Candidates: low-confidence detections no tracklet can explain.
    std::vector<size_t> candidates;
    for (size_t j = 0; j < dets.size(); ++j)
    {
        float nearest = distance[0][j];
        for (size_t i = 1; i < distance.size(); ++i)
        {
            nearest = std::min(nearest, distance[i][j]);
        }
        if (nearest > kMahalanobisLimit && dets[j].prob < config_.track_thresh)
        {
            candidates.push_back(j);
        }
    }
    if (candidates.empty())
    {
        return;
    }

    // Keep a candidate unless it overlaps another one, in which case only the
    // most confident member of the overlapping cluster is boosted.
    std::vector<size_t> remaining;
    std::vector<size_t> crowded;
    for (size_t a = 0; a < candidates.size(); ++a)
    {
        float best_overlap = 0.0f;
        for (size_t b = 0; b < candidates.size(); ++b)
        {
            if (a != b)
            {
                best_overlap = std::max(best_overlap,
                                        rectIou(dets[candidates[a]].rect, dets[candidates[b]].rect));
            }
        }
        if (best_overlap <= kDuoIouLimit)
        {
            remaining.push_back(candidates[a]);
        }
        else
        {
            crowded.push_back(a);
        }
    }

    for (const size_t a : crowded)
    {
        float cluster_best = dets[candidates[a]].prob;
        for (const size_t b : crowded)
        {
            if (b != a &&
                rectIou(dets[candidates[a]].rect, dets[candidates[b]].rect) > kDuoIouLimit)
            {
                cluster_best = std::max(cluster_best, dets[candidates[b]].prob);
            }
        }
        if (dets[candidates[a]].prob == cluster_best)
        {
            remaining.push_back(candidates[a]);
        }
    }

    for (const size_t index : remaining)
    {
        dets[index].prob = config_.track_thresh + 1e-4f;
    }
}

std::vector<STrackPtr> BoostTrackTracker::update(const std::vector<Object>& objects)
{
    frame_id_++;

    const bool use_appearance = config_.feature_budget != 0;
    const float det_thresh = config_.track_thresh;
    // Upstream gates on an IoU *similarity*; TrackerConfig::match_thresh is the
    // matching IoU *distance*.
    const float iou_threshold = 1.0f - config_.match_thresh;

    // Upstream warps every tracker before predicting.
    if (has_motion_)
    {
        for (auto& track : trackers_)
        {
            track->applyAffine(motion_);
            track->applyAffineToObservations(motion_);
        }
        has_motion_ = false;
    }

    for (auto& track : trackers_)
    {
        track->predict();
    }

    std::vector<float> track_confidence(trackers_.size(), 0.0f);
    for (size_t i = 0; i < trackers_.size(); ++i)
    {
        track_confidence[i] = trackConfidence(*trackers_[i], frame_id_);
    }

    // The boosts rewrite the detector score, so they need every detection, not
    // just the ones that already clear det_thresh. det_geometry only supplies
    // boxes and labels for that; the boosted scores live in `dets`.
    std::vector<Object> dets;
    std::vector<STrackPtr> det_geometry;
    dets.reserve(objects.size());
    det_geometry.reserve(objects.size());
    for (const auto& object : objects)
    {
        if (!isValidDetection(object))
        {
            continue;
        }
        dets.push_back(object);
        det_geometry.push_back(std::make_shared<STrack>(object));
    }

    dloConfidenceBoost(dets, det_geometry, track_confidence);
    duoConfidenceBoost(dets, det_geometry);

    std::vector<STrackPtr> det_stracks;
    det_stracks.reserve(dets.size());
    for (const auto& det : dets)
    {
        if (det.prob < det_thresh)
        {
            continue;
        }
        auto strack = std::make_shared<STrack>(det);
        if (use_appearance)
        {
            strack->updateSmoothFeature(det.feature, 1.0f);
        }
        det_stracks.push_back(strack);
    }

    std::vector<int> unmatched_det_idx;
    std::vector<int> unmatched_track_idx;
    for (size_t j = 0; j < det_stracks.size(); ++j)
    {
        unmatched_det_idx.push_back(static_cast<int>(j));
    }
    for (size_t i = 0; i < trackers_.size(); ++i)
    {
        unmatched_track_idx.push_back(static_cast<int>(i));
    }

    if (!trackers_.empty() && !det_stracks.empty())
    {
        const auto iou = calcIouSimilarity(trackers_, det_stracks);
        const auto mahalanobis =
            mahalanobisSimilarity(calcMahalanobisDistance(trackers_, det_stracks));

        std::vector<std::vector<float>> similarity = iou;
        for (size_t i = 0; i < trackers_.size(); ++i)
        {
            const Rect& track = trackers_[i]->getObject().rect;
            for (size_t j = 0; j < det_stracks.size(); ++j)
            {
                // Tracklet-confidence-gated fusion: when IoU is below threshold
                // the confidence-dependent terms (iou-boost, shape) are zeroed,
                // but the Mahalanobis term is still added for all pairs
                // (matching the original BoostTrack association).
                float confidence =
                    track_confidence[i] * det_stracks[j]->getObject().prob;
                if (iou[i][j] < iou_threshold)
                {
                    confidence = 0.0f;
                }
                similarity[i][j] += kLambdaIou * confidence * iou[i][j];
                similarity[i][j] += kLambdaMhd * mahalanobis[i][j];
                similarity[i][j] += kLambdaShape * confidence *
                                    shapeSimilarity(track, det_stracks[j]->getObject().rect);
            }
        }

        std::vector<std::vector<float>> embedding;
        if (use_appearance)
        {
            embedding = FeatureMetric::smoothCosineSimilarity(trackers_, det_stracks);
            const float lambda_emb =
                (1.0f + kLambdaIou + kLambdaShape + kLambdaMhd) * 1.5f;
            for (size_t i = 0; i < embedding.size(); ++i)
            {
                for (size_t j = 0; j < embedding[i].size(); ++j)
                {
                    similarity[i][j] += lambda_emb * embedding[i][j];
                }
            }
        }

        // Upstream tests the fused cost for its shortcut, not the raw IoU.
        std::vector<std::vector<int>> matches_idx;
        matchSimilarity(similarity, similarity, iou_threshold, matches_idx);

        std::vector<bool> track_matched(trackers_.size(), false);
        std::vector<bool> det_matched(det_stracks.size(), false);
        for (const auto& match_idx : matches_idx)
        {
            const size_t i = match_idx[0];
            const size_t j = match_idx[1];
            // A pair survives on IoU alone, or on half the IoU gate plus a
            // strong appearance agreement.
            bool valid = iou[i][j] >= iou_threshold;
            if (!valid && use_appearance)
            {
                valid = iou[i][j] >= iou_threshold / 2.0f && embedding[i][j] >= 0.75f;
            }
            if (!valid)
            {
                continue;
            }
            track_matched[i] = true;
            det_matched[j] = true;
            trackers_[i]->update(*det_stracks[j], frame_id_);
            trackers_[i]->recordObservation(det_stracks[j]->getObject());
            if (use_appearance)
            {
                trackers_[i]->updateSmoothFeature(
                    det_stracks[j]->getObject().feature,
                    embeddingAlpha(det_stracks[j]->getObject().prob, det_thresh));
            }
        }

        unmatched_track_idx.clear();
        unmatched_det_idx.clear();
        for (size_t i = 0; i < trackers_.size(); ++i)
        {
            if (!track_matched[i])
            {
                unmatched_track_idx.push_back(static_cast<int>(i));
            }
        }
        for (size_t j = 0; j < det_stracks.size(); ++j)
        {
            if (!det_matched[j])
            {
                unmatched_det_idx.push_back(static_cast<int>(j));
            }
        }
    }

    for (const int idx : unmatched_track_idx)
    {
        trackers_[idx]->markAsLost();
    }

    for (const int idx : unmatched_det_idx)
    {
        auto track = det_stracks[idx];
        track->activate(frame_id_, nextTrackId());
        trackers_.push_back(track);
    }

    std::vector<STrackPtr> output;
    std::vector<STrackPtr> kept;
    kept.reserve(trackers_.size());
    for (const auto& track : trackers_)
    {
        const unsigned long long since_update = frame_id_ - track->getFrameId();
        if (since_update < 1 &&
            (track->hitStreak() >= config_.min_hits || frame_id_ <= config_.min_hits))
        {
            output.push_back(track);
        }
        if (since_update <= config_.max_age)
        {
            kept.push_back(track);
        }
        else
        {
            track->markAsRemoved();
        }
    }
    trackers_ = std::move(kept);

    return output;
}

}
