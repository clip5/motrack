#pragma once
#include "core/BaseTracker.h"

namespace motrack
{

// BoostTrack: BoT-SORT-style fused association (IoU + Mahalanobis + shape +
// Re-ID, all gated by a tracklet confidence) plus the confidence-guided
// detection boosts that give the method its name — DLO lifts the score of a
// detection that agrees with an existing tracklet, DUO lifts the score of a
// low-confidence detection that no tracklet can explain. Logic follows the
// official implementation (vukasin-stanojevic/BoostTrack, tracker/); see
// docs/boost_track.md.
class BoostTrackTracker : public BaseTracker
{
public:
    using BaseTracker::BaseTracker;

    std::vector<STrackPtr> update(const std::vector<Object>& objects) override;

    void setMotionCompensation(const Affine& affine) override;

private:
    // Detection-likelihood-observation boost: raise the score of detections
    // that match an existing tracklet well enough to survive det_thresh.
    void dloConfidenceBoost(std::vector<Object>& dets,
                            const std::vector<STrackPtr>& det_geometry,
                            const std::vector<float>& track_confidence) const;

    // Detection-unmatched-observation boost: raise the score of low-confidence
    // detections that no tracklet can explain, so a newly appearing object is
    // not lost to the detector threshold.
    void duoConfidenceBoost(std::vector<Object>& dets,
                            const std::vector<STrackPtr>& det_geometry) const;

    std::vector<STrackPtr> trackers_;

    Affine motion_{};
    bool has_motion_ = false;
};

}
