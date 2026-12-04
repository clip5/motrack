#pragma once
#include "core/BaseTracker.h"

namespace motrack
{

// BoT-Sort: ByteTrack's high/low-score two-stage association plus
// camera-motion compensation (caller-supplied affine) and Re-ID gated IoU in
// the first stage. Logic follows the official implementation
// (NirAharon/BoT-SORT, tracker/bot_sort.py); see docs/bot_sort.md.
class BoTSortTracker : public BaseTracker
{
public:
    using BaseTracker::BaseTracker;

    std::vector<STrackPtr> update(const std::vector<Object>& objects) override;

    void setMotionCompensation(const Affine& affine) override;

private:
    std::vector<STrackPtr> tracked_stracks_;
    std::vector<STrackPtr> lost_stracks_;

    Affine motion_{};
    bool has_motion_ = false;
};

}
