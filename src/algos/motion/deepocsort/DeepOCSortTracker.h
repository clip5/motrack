#pragma once
#include "core/BaseTracker.h"

namespace motrack
{

// DeepOC-SORT: OC-Sort's observation-centric momentum (OCM) and observation
// re-update (OCR) with a Re-ID term fused into the single association stage.
// The embedding weight adapts per row / column, so an ambiguous appearance cue
// cannot override geometry, and the track embedding itself is smoothed with a
// confidence-dependent EMA. Logic follows the official implementation
// (GerardMaggiolino/Deep-OC-SORT, trackers/ocsort_embedding/); see
// docs/deep_oc_sort.md.
class DeepOCSortTracker : public BaseTracker
{
public:
    using BaseTracker::BaseTracker;

    std::vector<STrackPtr> update(const std::vector<Object>& objects) override;

    void setMotionCompensation(const Affine& affine) override;

private:
    // Single pool, like upstream: an unmatched track is frozen in place and
    // stays associable until it exceeds max_age.
    std::vector<STrackPtr> trackers_;

    Affine motion_{};
    bool has_motion_ = false;
};

}
