#include "STrack.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace motrack
{
STrack::STrack(const Object& object) :
    kalman_filter_(),
    mean_(),
    covariance_(),
    object_(object),
    state_(STrackState::New),
    is_activated_(false),
    track_id_(0),
    frame_id_(0),
    start_frame_id_(0),
    tracklet_len_(0)
{
}

STrack::~STrack()
{
}

const Object& STrack::getObject() const
{
    return object_;
}

const STrackState& STrack::getSTrackState() const
{
    return state_;
}

const bool& STrack::isActivated() const
{
    return is_activated_;
}


const size_t& STrack::getTrackId() const
{
    return track_id_;
}

const size_t& STrack::getFrameId() const
{
    return frame_id_;
}

const size_t& STrack::getStartFrameId() const
{
    return start_frame_id_;
}

const size_t& STrack::getTrackletLength() const
{
    return tracklet_len_;
}

KalmanFilter::DetectBox box2Measure(const Rect& rect)
{
    return { rect.x + rect.width / 2,
        rect.y + rect.height / 2,
        rect.width / rect.height,
        rect.height};
}

void STrack::activate(const size_t& frame_id, const size_t& track_id)
{
    kalman_filter_.initiate(mean_, covariance_, box2Measure(object_.rect));

    last_observation_ = object_.rect;

    weak_cues_ = WeakCues();
    weak_cues_.last_score = object_.prob;

    updateRect();

    state_ = STrackState::Tracked;
    hit_streak_ = 0;
    if (frame_id == 1)
    {
        is_activated_ = true;
    }
    track_id_ = track_id;
    frame_id_ = frame_id;
    start_frame_id_ = frame_id;
    tracklet_len_ = 0;

    // Seed the history so the second observation already has a previous box to
    // measure direction from, exactly like Hybrid-Sort's last_observation.
    recordObservation(object_);
}

void STrack::reActivate(const STrack &new_track, const size_t &frame_id, const int &new_track_id)
{
    kalman_filter_.update(mean_, covariance_, box2Measure(new_track.getObject().rect));

    updateRect();

    state_ = STrackState::Tracked;
    is_activated_ = true;
    object_.prob = new_track.getObject().prob;
    object_.label = new_track.getObject().label;
    object_.feature = new_track.getObject().feature;
    if (0 <= new_track_id)
    {
        track_id_ = new_track_id;
    }
    frame_id_ = frame_id;
    tracklet_len_ = 0;
    ++hit_streak_;
}

void STrack::predict()
{
    if (state_ != STrackState::Tracked)
    {
        mean_[7] = 0;
    }
    kalman_filter_.predict(mean_, covariance_);

    // Keep object_.rect in sync with the predicted state so IoU-based
    // association uses the predicted box, not the last observed one
    // (mirrors the original ByteTrack's live `tlwh` property).
    updateRect();
}

void STrack::update(const STrack &new_track, const size_t &frame_id)
{
    kalman_filter_.update(mean_, covariance_, box2Measure(new_track.getObject().rect));

    updateRect();

    state_ = STrackState::Tracked;
    is_activated_ = true;
    object_.prob = new_track.getObject().prob;
    object_.label = new_track.getObject().label;
    object_.feature = new_track.getObject().feature;
    frame_id_ = frame_id;
    tracklet_len_++;
    ++hit_streak_;
}

void STrack::markAsLost()
{
    state_ = STrackState::Lost;
    hit_streak_ = 0;
    weak_cues_.has_previous_score = false;
}

void STrack::markAsRemoved()
{
    state_ = STrackState::Removed;
}

void STrack::addFeature(const std::vector<float>& feature, size_t budget)
{
    if (feature.empty())
    {
        return;
    }
    feature_gallery_.push_back(feature);
    while (feature_gallery_.size() > budget)
    {
        feature_gallery_.erase(feature_gallery_.begin());
    }
}

const std::vector<std::vector<float>>& STrack::features() const
{
    return feature_gallery_;
}

void STrack::recordMomentum(const Rect& observed)
{
    momentum_x_ = (observed.x + observed.width / 2) - (last_observation_.x + last_observation_.width / 2);
    momentum_y_ = (observed.y + observed.height / 2) - (last_observation_.y + last_observation_.height / 2);
    last_observation_ = observed;
}

void boxCorners(const Rect& rect, float xs[4], float ys[4])
{
    xs[0] = rect.x;                ys[0] = rect.y;
    xs[1] = rect.x;                ys[1] = rect.y + rect.height;
    xs[2] = rect.x + rect.width;   ys[2] = rect.y;
    xs[3] = rect.x + rect.width;   ys[3] = rect.y + rect.height;
}

namespace
{
const size_t kMaxObservations = 32;

void addCornerDirection(float acc[4][2], const Rect& from, const Rect& to)
{
    float fx[4], fy[4], tx[4], ty[4];
    boxCorners(from, fx, fy);
    boxCorners(to, tx, ty);
    for (int c = 0; c < 4; ++c)
    {
        const float dx = tx[c] - fx[c];
        const float dy = ty[c] - fy[c];
        const float norm = std::sqrt(dx * dx + dy * dy) + 1e-6f;
        acc[c][0] += dx / norm;
        acc[c][1] += dy / norm;
    }
}
}

void STrack::recordObservation(const Object& observed)
{
    Observation obs;
    obs.frame_id = frame_id_;
    obs.object = observed;
    observations_.push_back(obs);
    while (observations_.size() > kMaxObservations)
    {
        observations_.erase(observations_.begin());
    }
    last_observation_ = observed.rect;
}

const Object* STrack::kPreviousObservation(size_t frame_id, unsigned int k) const
{
    for (unsigned int dt = k; dt >= 1; --dt)
    {
        if (frame_id < dt)
        {
            continue;
        }
        const size_t target = frame_id - dt;
        for (auto it = observations_.rbegin(); it != observations_.rend(); ++it)
        {
            if (it->frame_id == target)
            {
                return &it->object;
            }
        }
    }
    return observations_.empty() ? nullptr : &observations_.back().object;
}

void STrack::updateWeakCues(const Object& observed, unsigned int delta_t)
{
    float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    bool found = false;
    for (unsigned int dt = 1; dt <= delta_t; ++dt)
    {
        if (frame_id_ < dt)
        {
            break;
        }
        const size_t target = frame_id_ - dt;
        for (auto it = observations_.rbegin(); it != observations_.rend(); ++it)
        {
            if (it->frame_id == target)
            {
                addCornerDirection(acc, it->object.rect, observed.rect);
                found = true;
                break;
            }
        }
    }
    if (!found)
    {
        for (auto it = observations_.rbegin(); it != observations_.rend(); ++it)
        {
            if (it->frame_id < frame_id_)
            {
                addCornerDirection(acc, it->object.rect, observed.rect);
                found = true;
                break;
            }
        }
    }
    for (int c = 0; c < 4; ++c)
    {
        weak_cues_.corner_velocity[c][0] = acc[c][0];
        weak_cues_.corner_velocity[c][1] = acc[c][1];
    }

    // Tracklet Confidence Modeling: scalar Kalman update with F = [[1,1],[0,1]],
    // H = [1,0], R = 10.
    if (!weak_cues_.has_confidence)
    {
        weak_cues_.confidence = observed.prob;
        weak_cues_.confidence_velocity = 0.0f;
        weak_cues_.has_confidence = true;
    }
    else
    {
        const float innovation = observed.prob - weak_cues_.confidence;
        const float s = weak_cues_.confidence_cov[0][0] + 10.0f;
        const float k0 = weak_cues_.confidence_cov[0][0] / s;
        const float k1 = weak_cues_.confidence_cov[1][0] / s;
        weak_cues_.confidence += k0 * innovation;
        weak_cues_.confidence_velocity += k1 * innovation;
        const float p00 = weak_cues_.confidence_cov[0][0];
        const float p01 = weak_cues_.confidence_cov[0][1];
        const float p11 = weak_cues_.confidence_cov[1][1];
        weak_cues_.confidence_cov[0][0] = (1.0f - k0) * p00;
        weak_cues_.confidence_cov[0][1] = (1.0f - k0) * p01;
        weak_cues_.confidence_cov[1][0] = -k1 * p00 + p01;
        weak_cues_.confidence_cov[1][1] = -k1 * p01 + p11;
    }

    weak_cues_.previous_score = weak_cues_.last_score;
    weak_cues_.last_score = observed.prob;
    weak_cues_.has_previous_score = true;
}

void STrack::predictWeakCues()
{
    if (!weak_cues_.has_confidence)
    {
        return;
    }
    weak_cues_.confidence += weak_cues_.confidence_velocity;
    const float p00 = weak_cues_.confidence_cov[0][0];
    const float p01 = weak_cues_.confidence_cov[0][1];
    const float p11 = weak_cues_.confidence_cov[1][1];
    weak_cues_.confidence_cov[0][0] = p00 + 2.0f * p01 + p11 + 1.0f;
    weak_cues_.confidence_cov[0][1] = p01 + p11;
    weak_cues_.confidence_cov[1][0] = p01 + p11;
    weak_cues_.confidence_cov[1][1] = p11 + 1e-4f;
}

namespace
{
Rect warpRect(const Rect& rect, const Affine& affine)
{
    const float x1 = affine.a11 * rect.x + affine.a12 * rect.y + affine.tx;
    const float y1 = affine.a21 * rect.x + affine.a22 * rect.y + affine.ty;
    const float x2 = affine.a11 * (rect.x + rect.width) + affine.a12 * (rect.y + rect.height) + affine.tx;
    const float y2 = affine.a21 * (rect.x + rect.width) + affine.a22 * (rect.y + rect.height) + affine.ty;
    return Rect(x1, y1, x2 - x1, y2 - y1);
}
}

void STrack::applyAffineToObservations(const Affine& affine)
{
    last_observation_ = warpRect(last_observation_, affine);
    for (auto& observation : observations_)
    {
        observation.object.rect = warpRect(observation.object.rect, affine);
    }
}

void STrack::applyAffine(const Affine& affine)
{
    // BoT-Sort's multi_gmc: the 2x2 linear part acts on every state pair
    // (centre, size and both velocities) while the translation only moves the
    // centre, and the covariance is transformed with the same block matrix.
    Eigen::Matrix<float, 8, 8> transform = Eigen::Matrix<float, 8, 8>::Zero();
    for (int block = 0; block < 4; ++block)
    {
        transform.block<2, 2>(block * 2, block * 2) << affine.a11, affine.a12,
                                                          affine.a21, affine.a22;
    }

    mean_ = mean_ * transform.transpose();
    mean_(0) += affine.tx;
    mean_(1) += affine.ty;
    covariance_ = transform * covariance_ * transform.transpose();

    updateRect();
}

void STrack::updateSmoothFeature(const std::vector<float>& feature, float alpha)
{
    if (feature.empty())
    {
        return;
    }

    std::vector<float> normalized = feature;
    float norm = 0.0f;
    for (const float value : normalized)
    {
        norm += value * value;
    }
    norm = std::sqrt(norm);
    if (norm <= 0.0f)
    {
        return;
    }
    for (float& value : normalized)
    {
        value /= norm;
    }

    if (smooth_feature_.size() != normalized.size())
    {
        smooth_feature_ = normalized;
        return;
    }

    float smoothed_norm = 0.0f;
    for (size_t i = 0; i < smooth_feature_.size(); ++i)
    {
        smooth_feature_[i] = alpha * smooth_feature_[i] + (1.0f - alpha) * normalized[i];
        smoothed_norm += smooth_feature_[i] * smooth_feature_[i];
    }
    smoothed_norm = std::sqrt(smoothed_norm);
    if (smoothed_norm > 0.0f)
    {
        for (float& value : smooth_feature_)
        {
            value /= smoothed_norm;
        }
    }
}

void STrack::updateRect()
{
    object_.rect.width = mean_[2] * mean_[3];
    object_.rect.height = mean_[3];
    object_.rect.x = mean_[0] - object_.rect.width / 2;
    object_.rect.y = mean_[1] - object_.rect.height / 2;
}

}