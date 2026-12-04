#pragma once

#include "KalmanFilter.h"
#include "Motrack.h"
#include <cstddef>
#include <memory>
#include <vector>

namespace motrack
{

enum class STrackState {
    New = 0,
    Tracked = 1,
    Lost = 2,
    Removed = 3,
};

class STrack
{
public:
    STrack(const Object& object);
    ~STrack();

    const Object& getObject() const;
    const STrackState& getSTrackState() const;

    const bool& isActivated() const;
    const size_t& getTrackId() const;
    const size_t& getFrameId() const;
    const size_t& getStartFrameId() const;
    const size_t& getTrackletLength() const;

    void activate(const size_t& frame_id, const size_t& track_id);
    void reActivate(const STrack &new_track, const size_t &frame_id, const int &new_track_id = -1);

    void predict();
    void update(const STrack &new_track, const size_t &frame_id);

    void markAsLost();
    void markAsRemoved();

    // Consecutive frames this track has been matched. Reset on a miss, so
    // together with TrackerConfig::min_hits it gates what Sort / OC-Sort report.
    unsigned int hitStreak() const { return hit_streak_; }
    void resetHitStreak() { hit_streak_ = 0; }

    // Appearance gallery (used by DeepSort / JDE style trackers). Motion-only
    // trackers simply never call addFeature.
    void addFeature(const std::vector<float>& feature, size_t budget);
    const std::vector<std::vector<float>>& features() const;

    // Observed motion direction between the last two matched observations,
    // used by OC-Sort's observation-centric momentum term. Feed it the raw
    // detection rect after update()/reActivate().
    void recordMomentum(const Rect& observed);
    float momentumX() const { return momentum_x_; }
    float momentumY() const { return momentum_y_; }

    // Most recent matched observation. Both momentum directions are measured
    // from it, so it must never be the Kalman prediction/posterior box.
    const Rect& lastObservation() const { return last_observation_; }

    // ---- observation history ----
    // Matched observations in chronological order, capped at kMaxObservations.
    // Trackers that measure motion or confidence from raw observations read
    // them here instead of from the Kalman state.
    struct Observation
    {
        size_t frame_id{};
        Object object{};
    };

    void recordObservation(const Object& observed);

    // Observation `k` frames before `frame_id`, falling back to the most recent
    // earlier one; nullptr when the track has no observation yet. Mirrors
    // Hybrid-Sort's k_previous_obs.
    const Object* kPreviousObservation(size_t frame_id, unsigned int k) const;

    // ---- Hybrid-Sort weak cues ----
    // Robust OCM: velocity direction of each box corner, accumulated over the
    // last delta_t observations. Tracklet Confidence Modeling: a
    // constant-velocity filter over the detection confidence.
    struct WeakCues
    {
        float corner_velocity[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float confidence = 0.0f;
        float confidence_velocity = 0.0f;
        float confidence_cov[2][2] = {{10.0f, 0.0f}, {0.0f, 10000.0f}};
        float last_score = 0.0f;
        float previous_score = 0.0f;
        bool has_confidence = false;
        bool has_previous_score = false;
    };

    void updateWeakCues(const Object& observed, unsigned int delta_t);
    void predictWeakCues();
    const WeakCues& weakCues() const { return weak_cues_; }

    // Camera-motion compensation: BoT-Sort applies the caller's affine to the
    // whole Kalman state (position, size and their velocities) after predict().
    void applyAffine(const Affine& affine);

    // Camera-motion compensation for the raw observation history.
    // applyAffine() only warps the Kalman state; DeepOC-Sort also has to
    // move the boxes its OCM / OCR terms measure against.
    void applyAffineToObservations(const Affine& affine);

    // ---- appearance (BoT-Sort) ----
    // Exponentially smoothed, L2-normalised embedding. BoT-Sort compares the
    // smoothed track embedding against the detection embedding instead of a
    // gallery minimum. No-op for an empty feature.
    void updateSmoothFeature(const std::vector<float>& feature, float alpha);
    const std::vector<float>& smoothFeature() const { return smooth_feature_; }

    // Kalman state, read-only, for trackers that gate on the predicted
    // distribution (BoostTrack's Mahalanobis term).
    const KalmanFilter::StateMean& stateMean() const { return mean_; }
    const KalmanFilter::StateCov& stateCovariance() const { return covariance_; }

private:
    KalmanFilter kalman_filter_;
    KalmanFilter::StateMean mean_;
    KalmanFilter::StateCov covariance_;

    Object object_;
    STrackState state_;

    std::vector<std::vector<float>> feature_gallery_;

    float momentum_x_ = 0.0f;
    float momentum_y_ = 0.0f;

    Rect last_observation_{};

    std::vector<Observation> observations_;
    WeakCues weak_cues_;
    std::vector<float> smooth_feature_;

    unsigned int hit_streak_ = 0;

    bool is_activated_;
    size_t track_id_;
    size_t frame_id_;
    size_t start_frame_id_;
    size_t tracklet_len_;

    void updateRect();
};

// Box corner order used by the Hybrid-Sort velocity cue: top-left, bottom-left,
// top-right, bottom-right. Writer (STrack::updateWeakCues) and reader (the
// Hybrid-Sort association cost) must agree on it, so both go through here.
void boxCorners(const Rect& rect, float xs[4], float ys[4]);

using STrackPtr = std::shared_ptr<STrack>;

}