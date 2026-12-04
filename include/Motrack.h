#pragma once
#include <memory>
#include <utility>
#include <vector>

namespace motrack
{
struct Rect
{
    float x{}, y{}, width{}, height{};

    Rect() = default;
    Rect(float x_, float y_, float width_, float height_)
    : x(x_), y(y_), width(width_), height(height_) {};
};

struct Object
{
    float prob{};
    unsigned int label{};
    Rect rect{};
    // Optional appearance embedding (e.g. Re-ID feature). Empty for
    // motion-only algorithms (ByteTrack / Sort / OC-Sort); required for
    // DeepSort / JDE appearance association. All vectors must share the same
    // dimensionality within one run.
    std::vector<float> feature{};

    Object() = default;
    Object(float prob_, unsigned int label_, Rect rect_)
    : prob(prob_), label(label_), rect(rect_) {};
    Object(float prob_, unsigned int label_, Rect rect_, std::vector<float> feature_)
    : prob(prob_), label(label_), rect(rect_), feature(std::move(feature_)) {};
};

struct Track
{
    bool b_activated{};
    unsigned long long track_id{};
    unsigned long long frame_id{};
    Object object{};

    Track() = default;
    Track(bool b_activated_, unsigned long long track_id_, unsigned long long frame_id_, Object obj_)
    : b_activated(b_activated_), track_id(track_id_), frame_id(frame_id_), object(obj_) {};
};

// Frame-to-frame affine transform, supplied by the caller (e.g. from OpenCV
// ECC / ORB feature matching) for camera-motion compensation. BoT-SORT applies
// it to the predicted Kalman state; trackers that do not compensate ignore it.
//   x' = a11 * x + a12 * y + tx
//   y' = a21 * x + a22 * y + ty
struct Affine
{
    float a11{1.0f}, a12{0.0f}, tx{0.0f};
    float a21{0.0f}, a22{1.0f}, ty{0.0f};
};

// Supported tracking algorithms.
// Motion-only association: ByteTrack (two/three-stage IoU), Sort (single-stage
// IoU), OC-Sort (IoU + observation-centric re-update / momentum), Hybrid-Sort
// (HMIoU + robust OCM + tracklet confidence modeling, three stages).
// Motion + optional appearance: BoT-Sort (camera-motion compensation + Re-ID
// gated IoU in the first stage), DeepOC-Sort (OC-Sort's OCM / OCR plus an
// adaptively weighted Re-ID term), BoostTrack (confidence-guided detection
// boosting + Mahalanobis / shape / Re-ID similarity fusion).
// Appearance-based association: DeepSort (cascade matching + Re-ID features),
// JDE (detection head already emits an embedding per box, joint association).
enum class TrackerType
{
    ByteTrack = 0,
    Sort      = 1,
    OCSort    = 2,
    DeepSort  = 3,
    JDE       = 4,
    HybridSort = 5,
    BoTSort   = 6,
    DeepOCSort = 7,
    BoostTrack = 8,
};

// One configuration struct shared by all algorithms. Each algorithm reads the
// fields it needs; unused fields are ignored.
struct TrackerConfig
{
    unsigned int max_age = 30;        // frames a track survives unmatched
    unsigned int min_hits = 3;        // consecutive matches before a track is reported (Sort / OC-Sort; 0 = report immediately)
    float track_thresh = 0.5f;        // high/low detection split (ByteTrack) or det filter (Sort)
    float high_thresh  = 0.6f;        // min prob to seed a new track (ByteTrack)
    float match_thresh = 0.8f;        // IoU-cost gate for assignment (1 - IoU >= thresh rejected)

    // ---- appearance / motion-fusion parameters (DeepSort / JDE / OC-Sort) ----
    float appearance_thresh = 0.3f;   // cosine-distance gate for appearance matching
    float lambda_weight     = 0.98f;  // weight mixing motion and appearance costs: cost = lambda*motion + (1-lambda)*appearance
    unsigned int feature_dim = 512;   // reserved: not read yet, embeddings are compared only against the per-track gallery
    unsigned int feature_budget = 100;// max stored embeddings per track (FIFO, oldest dropped); 0 disables appearance matching
};

class BaseTracker;

// Unified facade. Same simple API as the original ByteTracker: construct with
// an algorithm type, feed detections per frame, get tracks back.
class Tracker
{
public:
    Tracker(TrackerType type, const TrackerConfig& config = TrackerConfig());
    ~Tracker();

    std::vector<Track> update(const std::vector<Object>& objects);

    // Camera-motion compensation for the upcoming update() call: the affine
    // maps the previous frame's coordinates to the current frame's. Consumed
    // by BoT-Sort, DeepOC-Sort and BoostTrack; every other algorithm ignores
    // it. Cleared after each update(), so a caller must set it again per frame.
    void setMotionCompensation(const Affine& affine);

    TrackerType type() const { return type_; }

private:
    TrackerType type_;
    std::shared_ptr<BaseTracker> impl_;
};

// Factory helper, equivalent to constructing Tracker directly.
std::shared_ptr<Tracker> createTracker(TrackerType type, const TrackerConfig& config = TrackerConfig());
}
