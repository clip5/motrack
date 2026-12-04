#include "DeepOCSortTracker.h"
#include "core/Association.h"
#include "core/FeatureMetric.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace motrack
{

namespace
{

// Official Deep-OC-SORT defaults (trackers/ocsort_embedding/ocsort.py). Only
// the thresholds TrackerConfig already carries are read from the config; the
// OC-Sort / Re-ID specific weights stay here.
const unsigned int kDeltaT = 3;      // observations back the velocity is measured over
const float kInertia = 0.2f;         // weight of the OCM angle reward
const float kEmbWeight = 0.75f;      // w_association_emb
const float kEmbAlphaFixed = 0.95f;  // alpha_fixed_emb
const float kAwParam = 0.5f;         // aw_param, the `bottom` of the adaptive weighting

const float kPi = 3.14159265358979323846f;

// Unit direction between two box centres. The 1e-6 floor mirrors upstream's
// speed_direction, which never fails on coincident boxes.
void unitDirection(const Rect& from, const Rect& to, float& dx, float& dy)
{
    const float vx = (to.x + to.width / 2.0f) - (from.x + from.width / 2.0f);
    const float vy = (to.y + to.height / 2.0f) - (from.y + from.height / 2.0f);
    const float norm = std::sqrt(vx * vx + vy * vy) + 1e-6f;
    dx = vx / norm;
    dy = vy / norm;
}

// Direction the track travelled between its observation kDeltaT frames back
// and its most recent one. (0, 0) until it has two distinct observations, which
// zeroes the OCM reward exactly like upstream's `velocity = None`.
void velocityDirection(const STrack& track, float& dx, float& dy)
{
    const Object* previous = track.kPreviousObservation(track.getFrameId(), kDeltaT);
    const Rect& last = track.lastObservation();
    unitDirection(previous != nullptr ? previous->rect : last, last, dx, dy);
}

// Adaptive embedding weight: a row (or column) whose best candidate is barely
// better than the runner-up contributes less, so an ambiguous appearance cue
// cannot override geometry. The row and column factors are both derived from
// the *original* similarities, then multiplied together with w_association_emb.
void adaptiveWeight(std::vector<std::vector<float>>& embedding, float weight, float bottom)
{
    if (embedding.empty() || embedding[0].empty())
    {
        return;
    }
    const size_t rows = embedding.size();
    const size_t cols = embedding[0].size();

    auto factor = [bottom](float first, float second) {
        if (first == 0.0f)
        {
            return 0.0f;
        }
        return 1.0f - std::max(second / first - bottom, 0.0f) / (1.0f - bottom);
    };
    auto topTwo = [](const std::vector<float>& values, float& first, float& second) {
        first = -std::numeric_limits<float>::infinity();
        second = first;
        for (const float value : values)
        {
            if (value > first)
            {
                second = first;
                first = value;
            }
            else if (value > second)
            {
                second = value;
            }
        }
    };

    std::vector<std::vector<float>> weights(rows, std::vector<float>(cols, weight));

    if (cols >= 2)
    {
        for (size_t i = 0; i < rows; ++i)
        {
            float first = 0.0f, second = 0.0f;
            topTwo(embedding[i], first, second);
            const float f = factor(first, second);
            for (size_t j = 0; j < cols; ++j)
            {
                weights[i][j] *= f;
            }
        }
    }

    if (rows >= 2)
    {
        std::vector<float> column(rows);
        for (size_t j = 0; j < cols; ++j)
        {
            for (size_t i = 0; i < rows; ++i)
            {
                column[i] = embedding[i][j];
            }
            float first = 0.0f, second = 0.0f;
            topTwo(column, first, second);
            const float f = factor(first, second);
            for (size_t i = 0; i < rows; ++i)
            {
                weights[i][j] *= f;
            }
        }
    }

    for (size_t i = 0; i < rows; ++i)
    {
        for (size_t j = 0; j < cols; ++j)
        {
            embedding[i][j] = weights[i][j] * embedding[i][j];
        }
    }
}

// Embedding EMA weight: alpha_fixed_emb at full detector confidence, rising to
// 1 as the confidence drops to det_thresh, i.e. a shaky detection barely moves
// the track embedding.
float embeddingAlpha(float prob, float det_thresh)
{
    const float trust = (prob - det_thresh) / std::max(1.0f - det_thresh, 1e-6f);
    return kEmbAlphaFixed + (1.0f - kEmbAlphaFixed) * (1.0f - trust);
}

void applyUpdate(const STrackPtr& track, const STrackPtr& det, unsigned long long frame_id,
                 bool with_feature, float det_thresh)
{
    track->update(*det, frame_id);
    track->recordObservation(det->getObject());
    if (with_feature)
    {
        track->updateSmoothFeature(det->getObject().feature,
                                   embeddingAlpha(det->getObject().prob, det_thresh));
    }
}

} // namespace

void DeepOCSortTracker::setMotionCompensation(const Affine& affine)
{
    motion_ = affine;
    has_motion_ = true;
}

std::vector<STrackPtr> DeepOCSortTracker::update(const std::vector<Object>& objects)
{
    frame_id_++;

    const bool use_appearance = config_.feature_budget != 0;
    const float det_thresh = config_.track_thresh;
    // Upstream gates on an IoU *similarity*; TrackerConfig::match_thresh is the
    // matching IoU *distance*.
    const float iou_threshold = 1.0f - config_.match_thresh;

    std::vector<STrackPtr> det_stracks;
    det_stracks.reserve(objects.size());
    for (const auto& object : objects)
    {
        if (!isValidDetection(object) || object.prob <= det_thresh)
        {
            continue;
        }
        auto det = std::make_shared<STrack>(object);
        if (use_appearance)
        {
            det->updateSmoothFeature(object.feature, 1.0f);
        }
        det_stracks.push_back(det);
    }

    // Upstream warps every tracker before predicting, and it warps the raw
    // observations too because OCM / OCR measure against them.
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
        // ---- stage 1: IoU + OCM angle reward + adaptively weighted Re-ID ----
        const auto iou = calcIouSimilarity(trackers_, det_stracks);
        std::vector<std::vector<float>> similarity = iou;

        for (size_t i = 0; i < trackers_.size(); ++i)
        {
            const Object* previous = trackers_[i]->kPreviousObservation(frame_id_, kDeltaT);
            if (previous == nullptr)
            {
                continue;   // upstream's valid_mask: no observation, no reward
            }
            float inertia_x = 0.0f, inertia_y = 0.0f;
            velocityDirection(*trackers_[i], inertia_x, inertia_y);
            for (size_t j = 0; j < det_stracks.size(); ++j)
            {
                float x = 0.0f, y = 0.0f;
                unitDirection(previous->rect, det_stracks[j]->getObject().rect, x, y);
                const float cos_angle =
                    std::min(1.0f, std::max(-1.0f, inertia_x * x + inertia_y * y));
                const float reward = (kPi / 2.0f - std::fabs(std::acos(cos_angle))) / kPi;
                similarity[i][j] += reward * kInertia * det_stracks[j]->getObject().prob;
            }
        }

        if (use_appearance)
        {
            auto embedding = FeatureMetric::smoothCosineSimilarity(trackers_, det_stracks);
            for (size_t i = 0; i < embedding.size(); ++i)
            {
                for (size_t j = 0; j < embedding[i].size(); ++j)
                {
                    if (iou[i][j] <= 0.0f)
                    {
                        embedding[i][j] = 0.0f;   // boxes must overlap at all
                    }
                }
            }
            adaptiveWeight(embedding, kEmbWeight, kAwParam);
            for (size_t i = 0; i < embedding.size(); ++i)
            {
                for (size_t j = 0; j < embedding[i].size(); ++j)
                {
                    similarity[i][j] += embedding[i][j];
                }
            }
        }

        // Upstream's shortcut tests the raw IoU matrix, not the fused cost.
        std::vector<std::vector<int>> matches_idx;
        matchSimilarity(similarity, iou, iou_threshold, matches_idx);

        std::vector<bool> track_matched(trackers_.size(), false);
        std::vector<bool> det_matched(det_stracks.size(), false);
        for (const auto& match_idx : matches_idx)
        {
            const size_t i = match_idx[0];
            const size_t j = match_idx[1];
            if (iou[i][j] < iou_threshold)
            {
                continue;   // rejected after the assignment, as upstream does
            }
            track_matched[i] = true;
            det_matched[j] = true;
            applyUpdate(trackers_[i], det_stracks[j], frame_id_, use_appearance, det_thresh);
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

        // ---- OCR: second round against the raw last observations ----
        if (!unmatched_det_idx.empty() && !unmatched_track_idx.empty())
        {
            std::vector<STrackPtr> left_tracks;
            std::vector<STrackPtr> left_dets;
            for (const int idx : unmatched_track_idx)
            {
                left_tracks.push_back(trackers_[idx]);
            }
            for (const int idx : unmatched_det_idx)
            {
                left_dets.push_back(det_stracks[idx]);
            }

            std::vector<std::vector<float>> left_iou(left_tracks.size(),
                                                     std::vector<float>(left_dets.size(), 0.0f));
            float best = 0.0f;
            for (size_t i = 0; i < left_tracks.size(); ++i)
            {
                for (size_t j = 0; j < left_dets.size(); ++j)
                {
                    // Upstream ignores the class here because MOT17 is
                    // single-class; keeping the label rule the rest of the
                    // library applies avoids cross-class swaps.
                    if (left_tracks[i]->getObject().label != left_dets[j]->getObject().label)
                    {
                        continue;
                    }
                    left_iou[i][j] = rectIou(left_tracks[i]->lastObservation(),
                                             left_dets[j]->getObject().rect);
                    best = std::max(best, left_iou[i][j]);
                }
            }

            if (best > iou_threshold)
            {
                std::vector<std::vector<float>> left_similarity = left_iou;
                if (use_appearance)
                {
                    // Unweighted and not IoU-masked, exactly like upstream.
                    const auto embedding =
                        FeatureMetric::smoothCosineSimilarity(left_tracks, left_dets);
                    for (size_t i = 0; i < embedding.size(); ++i)
                    {
                        for (size_t j = 0; j < embedding[i].size(); ++j)
                        {
                            left_similarity[i][j] += embedding[i][j];
                        }
                    }
                }

                // Upstream runs a plain assignment here, without the stage-1
                // shortcut, so the fused cost decides directly.
                std::vector<std::vector<float>> cost(left_similarity.size());
                for (size_t i = 0; i < left_similarity.size(); ++i)
                {
                    cost[i].resize(left_similarity[i].size());
                    for (size_t j = 0; j < left_similarity[i].size(); ++j)
                    {
                        cost[i][j] = -left_similarity[i][j];
                    }
                }
                std::vector<std::vector<int>> rematched;
                std::vector<int> unused_tracks, unused_dets;
                linearAssignment(cost, static_cast<int>(left_tracks.size()),
                                 static_cast<int>(left_dets.size()),
                                 std::numeric_limits<float>::max(),
                                 rematched, unused_tracks, unused_dets);

                std::vector<bool> left_track_matched(left_tracks.size(), false);
                std::vector<bool> left_det_matched(left_dets.size(), false);
                for (const auto& match_idx : rematched)
                {
                    const size_t i = match_idx[0];
                    const size_t j = match_idx[1];
                    if (left_iou[i][j] < iou_threshold)
                    {
                        continue;
                    }
                    left_track_matched[i] = true;
                    left_det_matched[j] = true;
                    applyUpdate(left_tracks[i], left_dets[j], frame_id_, use_appearance, det_thresh);
                }

                std::vector<int> still_tracks, still_dets;
                for (size_t i = 0; i < left_tracks.size(); ++i)
                {
                    if (!left_track_matched[i])
                    {
                        still_tracks.push_back(unmatched_track_idx[i]);
                    }
                }
                for (size_t j = 0; j < left_dets.size(); ++j)
                {
                    if (!left_det_matched[j])
                    {
                        still_dets.push_back(unmatched_det_idx[j]);
                    }
                }
                unmatched_track_idx = std::move(still_tracks);
                unmatched_det_idx = std::move(still_dets);
            }
        }
    }

    // Unmatched tracks are frozen in place (upstream's update(None)) and stay
    // associable until max_age.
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
