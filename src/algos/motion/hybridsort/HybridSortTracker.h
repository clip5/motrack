#pragma once
#include "core/BaseTracker.h"

namespace motrack
{

// Hybrid-SORT (AAAI 2024, "Weak Cues Matter for Online Multi-Object Tracking")
// - motion-only C++11 port, no Re-ID.
//
// Three association stages, all using Height-Modulated IoU (HMIoU) as the
// similarity instead of plain IoU:
//   1. high-score detections against the whole pool (tracked + lost), cost
//      fused with Robust OCM (4-corner velocity direction consistency) and
//      TCM (tracklet-confidence distance);
//   2. BYTE stage: low-score detections against the tracks left unmatched;
//   3. OCR stage: detections still unmatched against the tracks' last
//      *observed* boxes rather than their Kalman predictions.
//
// Weak cues:
//   HMIoU  height overlap ratio times IoU - boxes that overlap vertically are
//          far more likely to be the same object than boxes at the same
//          horizontal position but different scale.
//   OCM    per-corner velocity direction accumulated over the last delta_t
//          observations, weighted by the detection score.
//   TCM    a constant-velocity filter over the detection confidence of the
//          tracklet; a detection whose score is far from the predicted
//          confidence is a weaker match candidate.
class HybridSortTracker : public BaseTracker
{
public:
    using BaseTracker::BaseTracker;

    std::vector<STrackPtr> update(const std::vector<Object>& objects) override;

private:
    std::vector<STrackPtr> tracked_stracks_;
    std::vector<STrackPtr> lost_stracks_;
};

}
