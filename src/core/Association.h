#pragma once
#include "STrack.h"
#include <vector>

namespace motrack
{
using STrackPtr = std::shared_ptr<STrack>;

// Set/matrix helpers shared by all tracking algorithms.

// A detection is usable when its box and score are finite and its extents are
// positive. NaN/Inf coordinates would poison the Kalman state of every track
// they touch, and a non-positive extent makes the aspect ratio undefined.
bool isValidDetection(const Object &object);

// Union by track_id, preserving `a`'s order followed by new tracks from `b`.
std::vector<STrackPtr> jointStracks(const std::vector<STrackPtr> &a_tlist,
                                    const std::vector<STrackPtr> &b_tlist);

// Set difference by track_id, preserving `a`'s order.
std::vector<STrackPtr> subStracks(const std::vector<STrackPtr> &a_tlist,
                                  const std::vector<STrackPtr> &b_tlist);

// Compute IoU distance (1 - IoU) directly from STrack pairs.
// Returns an empty matrix when either side is empty.
std::vector<std::vector<float>> calcIouDistance(const std::vector<STrackPtr> &a_tracks,
                                                const std::vector<STrackPtr> &b_tracks);

// IoU similarity (IoU itself, not 1 - IoU) for the trackers that build an
// additive similarity cost. Pairs with mismatched labels score 0, mirroring
// calcIouDistance. Returns an empty matrix when either side is empty.
std::vector<std::vector<float>> calcIouSimilarity(const std::vector<STrackPtr> &a_tracks,
                                                  const std::vector<STrackPtr> &b_tracks);

// Squared Mahalanobis distance between each track's Kalman state and each
// detection, using only the diagonal of the state covariance (BoostTrack's
// approximation). Returns an empty matrix when either side is empty.
std::vector<std::vector<float>> calcMahalanobisDistance(const std::vector<STrackPtr> &tracks,
                                                        const std::vector<STrackPtr> &dets);

// IoU between two raw boxes; 0 when they do not overlap. Needed where the
// boxes are not the stracks' current ones (OC-Sort's OCR round compares the
// last *observation*, BoostTrack's DUO boost compares detections with each
// other).
float rectIou(const Rect &a, const Rect &b);

// OC-Sort / BoostTrack style matching over a similarity matrix: when
// `shortcut_matrix` has at most one entry above `threshold` per row and per
// column the pairs are taken directly, otherwise the assignment maximises the
// total `similarity`. Upstream tests the raw IoU matrix for the shortcut but
// assigns on the fused cost, which is why the two are separate arguments.
// Nothing is rejected here — callers apply their own IoU / appearance gate
// afterwards, like upstream's post-assignment filter.
void matchSimilarity(const std::vector<std::vector<float>> &similarity,
                     const std::vector<std::vector<float>> &shortcut_matrix,
                     const float &threshold,
                     std::vector<std::vector<int>> &matches);

// If a tracked strack (a) and a lost strack (b) overlap heavily (IoU > 0.85),
// drop the one with the shorter tracklet history.
void removeDuplicateStracks(const std::vector<STrackPtr> &a_stracks,
                            const std::vector<STrackPtr> &b_stracks,
                            std::vector<STrackPtr> &a_res,
                            std::vector<STrackPtr> &b_res);

// Hungarian (lapjv) assignment over a cost matrix.
// Matches whose cost exceeds thresh are rejected and reported as unmatched.
void linearAssignment(const std::vector<std::vector<float>> &cost_matrix,
                      const int &cost_matrix_size,
                      const int &cost_matrix_size_size,
                      const float &thresh,
                      std::vector<std::vector<int>> &matches,
                      std::vector<int> &a_unmatched,
                      std::vector<int> &b_unmatched);
}
