// Functional tests for every released tracker: Sort, ByteTrack, OC-Sort,
// Hybrid-Sort, BoT-Sort, DeepOC-Sort, BoostTrack, DeepSort, JDE.
//
// Each scenario feeds synthetic detections with known ground truth and checks
// per-algorithm invariants:
//   1. single-object linear motion -> exactly 1 track, same ID across frames
//   2. two crossing objects        -> both survive the crossing with 2 IDs
//   3. dropout (occlusion)         -> ID preserved after the blackout window
//   4. identity churn              -> track IDs never repeat after removal
// plus per-family specifics: min_hits gating, ByteTrack's unconfirmed gate,
// camera-motion compensation, Re-ID identity under a box swap, BoostTrack's
// confidence boost, DeepSort's cascade priority and JDE's high_thresh gate.
//
// Exit code 0 = every scenario passed for every algorithm.
#include "Motrack.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <utility>
#include <vector>

using namespace motrack;

static int g_failures = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::printf("  FAIL: %s (at %s:%d)\n", msg, __FILE__, __LINE__);\
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

namespace {

struct ScenarioResult
{
    size_t max_concurrent = 0;
    std::set<unsigned long long> ids_seen;
};

ScenarioResult runScenario(TrackerType type, const TrackerConfig& cfg,
                           const std::vector<std::vector<Object>>& frames)
{
    Tracker tracker(type, cfg);
    ScenarioResult res;
    for (const auto& objects : frames)
    {
        const auto tracks = tracker.update(objects);
        if (tracks.size() > res.max_concurrent)
        {
            res.max_concurrent = tracks.size();
        }
        for (const auto& t : tracks)
        {
            res.ids_seen.insert(t.track_id);
        }
    }
    return res;
}

// Build a linear-motion object: starts at (x0,y0), moves (dx,dy) per frame.
Object linearObject(float x0, float y0, float dx, float dy, float w, float h,
                    float prob, unsigned int label, int frame)
{
    return Object(prob, label,
                  Rect(x0 + dx * frame, y0 + dy * frame, w, h));
}

std::vector<std::vector<Object>> singleObject(int frames)
{
    std::vector<std::vector<Object>> frames_in;
    for (int f = 0; f < frames; ++f)
    {
        frames_in.push_back({linearObject(100, 100, 10, 5, 50, 50, 0.9f, 0, f)});
    }
    return frames_in;
}

// Two objects moving toward each other and swapping positions (crossing).
std::vector<std::vector<Object>> crossingObjects(int frames)
{
    std::vector<std::vector<Object>> frames_in;
    for (int f = 0; f < frames; ++f)
    {
        frames_in.push_back({
            linearObject(100, 100, 12, 0, 40, 40, 0.9f, 0, f),   // moves right
            linearObject(500, 100, -12, 0, 40, 40, 0.9f, 1, f),  // moves left
        });
    }
    return frames_in;
}

// One object visible for `visible` frames, missing for `dropout` frames
// (simulating occlusion / detector blackout), then reappearing on the same
// trajectory. Ground truth: the tracker SHOULD keep the same ID through the
// blackout (ByteTrack/OC-Sort do via the lost pool; Sort's max_age covers it
// if dropout < max_age).
std::vector<std::vector<Object>> dropoutObject(int visible, int dropout, int tail)
{
    std::vector<std::vector<Object>> frames_in;
    int f = 0;
    for (int i = 0; i < visible; ++i, ++f)
    {
        frames_in.push_back({linearObject(100, 100, 10, 0, 50, 50, 0.9f, 0, f)});
    }
    for (int i = 0; i < dropout; ++i, ++f)
    {
        frames_in.push_back({});
    }
    for (int i = 0; i < tail; ++i, ++f)
    {
        // continues the same trajectory (prediction should be close)
        frames_in.push_back({linearObject(100, 100, 10, 0, 50, 50, 0.9f, 0, f)});
    }
    return frames_in;
}

// Tracks that vanish permanently; a tracker must never reuse their IDs.
// Each cycle stays visible long enough to clear the default min_hits gate.
std::vector<std::vector<Object>> churnObjects(int cycles)
{
    std::vector<std::vector<Object>> frames_in;
    int f = 0;
    for (int c = 0; c < cycles; ++c)
    {
        // object appears for 5 frames, then disappears for max_age+5 frames
        for (int i = 0; i < 5; ++i, ++f)
        {
            frames_in.push_back({linearObject(100 + c * 300, 100, 5, 0, 50, 50, 0.9f, 0, f)});
        }
        for (int i = 0; i < 35; ++i, ++f)
        {
            frames_in.push_back({});
        }
    }
    return frames_in;
}

// Object absent for `lead` frames, then visible for `visible` frames.
std::vector<std::vector<Object>> gatedObject(int lead, int visible)
{
    std::vector<std::vector<Object>> frames_in;
    int f = 0;
    for (int i = 0; i < lead; ++i, ++f)
    {
        frames_in.push_back({});
    }
    for (int i = 0; i < visible; ++i, ++f)
    {
        frames_in.push_back({linearObject(100, 100, 5, 0, 50, 50, 0.9f, 0, f)});
    }
    return frames_in;
}

// Steady track with a single blackout frame in the middle.
std::vector<std::vector<Object>> blinkObject(int before, int after)
{
    std::vector<std::vector<Object>> frames_in;
    int f = 0;
    for (int i = 0; i < before; ++i, ++f)
    {
        frames_in.push_back({linearObject(100, 100, 5, 0, 50, 50, 0.9f, 0, f)});
    }
    frames_in.push_back({});
    ++f;
    for (int i = 0; i < after; ++i, ++f)
    {
        frames_in.push_back({linearObject(100, 100, 5, 0, 50, 50, 0.9f, 0, f)});
    }
    return frames_in;
}

// Number of tracks reported on each frame (runScenario only aggregates).
std::vector<size_t> emittedPerFrame(TrackerType type, const TrackerConfig& cfg,
                                    const std::vector<std::vector<Object>>& frames)
{
    Tracker tracker(type, cfg);
    std::vector<size_t> counts;
    counts.reserve(frames.size());
    for (const auto& objects : frames)
    {
        counts.push_back(tracker.update(objects).size());
    }
    return counts;
}

const char* algoName(TrackerType type)
{
    switch (type)
    {
    case TrackerType::Sort:       return "sort";
    case TrackerType::ByteTrack:  return "bytetrack";
    case TrackerType::OCSort:     return "ocsort";
    case TrackerType::HybridSort: return "hybridsort";
    case TrackerType::BoTSort:    return "botsort";
    case TrackerType::DeepOCSort: return "deepocsort";
    case TrackerType::BoostTrack: return "boosttrack";
    case TrackerType::DeepSort:   return "deepsort";
    case TrackerType::JDE:        return "jde";
    default:                      return "other";
    }
}

void report(const char* name, TrackerType type, const ScenarioResult& r)
{
    std::printf("  [%-11s] %-18s max_concurrent=%zu ids=%zu\n",
                algoName(type), name, r.max_concurrent, r.ids_seen.size());
}

TrackerConfig defaultCfg()
{
    TrackerConfig cfg;
    cfg.max_age = 30;
    cfg.track_thresh = 0.5f;
    cfg.high_thresh = 0.6f;
    cfg.match_thresh = 0.8f;
    return cfg;
}

void testSingleObject(TrackerType type)
{
    // 40 frames, one object: expect exactly 1 track ID, seen every frame.
    auto res = runScenario(type, defaultCfg(), singleObject(40));
    report("single", type, res);
    CHECK(res.ids_seen.size() == 1, "single object must yield exactly 1 track id");
    CHECK(res.max_concurrent == 1, "single object must yield 1 concurrent track");
}

void testCrossing(TrackerType type)
{
    // 40 frames, two objects swapping sides: expect 2 ids, never 3.
    auto res = runScenario(type, defaultCfg(), crossingObjects(40));
    report("crossing", type, res);
    CHECK(res.ids_seen.size() == 2, "crossing objects must keep 2 track ids");
    CHECK(res.max_concurrent <= 2, "crossing must not spawn extra tracks");
}

void testDropout(TrackerType type)
{
    // 15 visible + 10 blackout + 15 tail, max_age=30: same ID must survive.
    auto res = runScenario(type, defaultCfg(), dropoutObject(15, 10, 15));
    report("dropout", type, res);
    CHECK(res.ids_seen.size() == 1,
          "dropout < max_age: object must keep the same track id");
}

void testChurn(TrackerType type)
{
    // Repeated appear/disappear beyond max_age: ids must be unique per cycle
    // (no id reuse) — 4 cycles -> at least 4 distinct ids, none shared.
    auto res = runScenario(type, defaultCfg(), churnObjects(4));
    report("churn", type, res);
    CHECK(res.ids_seen.size() >= 4,
          "churn: each reappearance cycle must produce a fresh track id");
}

// Sort / OC-Sort only: they gate their output on min_hits consecutive matches.
void testMinHits(TrackerType type)
{
    // A track appearing after the first min_hits frames stays hidden until it
    // has been matched min_hits times in a row.
    {
        const auto counts = emittedPerFrame(type, defaultCfg(), gatedObject(5, 5));
        CHECK(counts[5] == 0 && counts[6] == 0 && counts[7] == 0,
              "min_hits: track must stay hidden until 3 consecutive matches");
        CHECK(counts[8] == 1 && counts[9] == 1,
              "min_hits: track must be reported once the streak reaches min_hits");
    }

    // frame_count <= min_hits: the very first frames report immediately.
    {
        const auto counts = emittedPerFrame(type, defaultCfg(), gatedObject(0, 2));
        CHECK(counts[0] == 1 && counts[1] == 1,
              "min_hits: tracks inside the first min_hits frames report immediately");
    }

    // A miss resets the streak, so the track must re-earn min_hits hits.
    {
        const auto counts = emittedPerFrame(type, defaultCfg(), blinkObject(6, 4));
        CHECK(counts[5] == 1, "min_hits: a steady track must be reported");
        CHECK(counts[6] == 0, "min_hits: an unmatched frame reports nothing");
        CHECK(counts[7] == 0 && counts[8] == 0,
              "min_hits: a miss must reset the consecutive-match counter");
        CHECK(counts[9] == 1,
              "min_hits: the streak must rebuild to min_hits after a miss");
    }

    // min_hits = 0 disables the gate.
    {
        TrackerConfig cfg = defaultCfg();
        cfg.min_hits = 0;
        const auto counts = emittedPerFrame(type, cfg, gatedObject(5, 3));
        CHECK(counts[5] == 1, "min_hits=0 must report a track on its first frame");
    }
}

} // namespace

// ByteTrack / DeepSort / JDE only report confirmed tracks: a track activated
// after the first frame stays invisible until its first match.
void testUnconfirmedGate(TrackerType type)
{
    Tracker tracker(type, defaultCfg());
    for (int f = 0; f < 5; ++f)
    {
        tracker.update({});
    }
    CHECK(tracker.update({linearObject(100, 100, 5, 0, 50, 50, 0.9f, 0, 0)}).empty(),
          "a track activated after frame 1 must not be reported yet");
    const auto tracks = tracker.update({linearObject(105, 100, 5, 0, 50, 50, 0.9f, 0, 1)});
    CHECK(tracks.size() == 1 && tracks[0].b_activated,
          "the track must be reported once it has been matched");
}

// BoT-Sort / DeepOC-Sort / BoostTrack: a camera pan shows up as one global jump
// in every detection. Without the affine the track is dropped and a new one is
// spawned; with it the same id must survive the pan.
void testMotionCompensation(TrackerType type)
{
    const int frames = 30;
    const int pan_frame = 10;
    const float pan = 200.0f;

    auto run = [&](bool compensate) {
        Tracker tracker(type, defaultCfg());
        std::set<unsigned long long> ids;
        for (int f = 0; f < frames; ++f)
        {
            const float shift = (f >= pan_frame) ? pan : 0.0f;
            if (compensate && f == pan_frame)
            {
                Affine affine;
                affine.tx = pan;
                tracker.setMotionCompensation(affine);
            }
            const auto tracks =
                tracker.update({linearObject(100 + shift, 100, 2, 0, 50, 50, 0.9f, 0, f)});
            for (const auto& t : tracks)
            {
                ids.insert(t.track_id);
            }
        }
        return ids.size();
    };

    CHECK(run(false) > 1, "an uncompensated camera pan must break the track");
    CHECK(run(true) == 1, "motion compensation must keep the track across a pan");
}

// Every Re-ID-aware tracker: two heavily overlapping objects whose
// boxes swap order in a single frame. IoU alone prefers the crossed pairing
// (and the swap then sticks), so the ids only survive when the Re-ID term is
// fused in. Both detections share a label because calcIouDistance never pairs
// mismatched labels.
void testAppearanceIdentity(TrackerType type)
{
    const int frames = 30;
    const int swap_frame = 10;
    const float base = 20.0f;   // B sits this far right of A before the swap
    const float speed = 10.0f;
    const float nudge = 15.0f;  // A jumps right / B jumps left by this much

    const std::vector<float> feat_a{1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> feat_b{0.0f, 1.0f, 0.0f, 0.0f};

    auto run = [&](bool with_appearance) {
        TrackerConfig cfg = defaultCfg();
        cfg.feature_budget = with_appearance ? 100 : 0;
        Tracker tracker(type, cfg);

        unsigned long long first_a = 0, first_b = 0, last_a = 0, last_b = 0;
        float xa = 100.0f;
        float xb = 100.0f + base;
        for (int f = 0; f < frames; ++f)
        {
            if (f == swap_frame)
            {
                xa += speed + nudge;
                xb += speed - nudge;
            }
            else if (f > 0)
            {
                xa += speed;
                xb += speed;
            }
            const Rect rect_a(xa, 100, 60, 60);
            const Rect rect_b(xb, 100, 60, 60);
            const std::vector<Object> objects{
                Object(0.9f, 0, rect_a, feat_a),
                Object(0.9f, 0, rect_b, feat_b),
            };
            for (const auto& t : tracker.update(objects))
            {
                const float centre_x = t.object.rect.x + t.object.rect.width / 2.0f;
                const float expect_a = rect_a.x + rect_a.width / 2.0f;
                const float expect_b = rect_b.x + rect_b.width / 2.0f;
                const bool on_a = std::fabs(centre_x - expect_a) < std::fabs(centre_x - expect_b);
                if (f == 0)
                {
                    (on_a ? first_a : first_b) = t.track_id;
                }
                else if (f == frames - 1)
                {
                    (on_a ? last_a : last_b) = t.track_id;
                }
            }
        }
        return std::make_pair(first_a == last_a && first_b == last_b, first_a != 0 && first_b != 0);
    };

    const auto with = run(true);
    const auto without = run(false);
    CHECK(with.second, "both overlapping objects must be tracked");
    CHECK(with.first, "distinct embeddings must keep each object on its own id");
    CHECK(!without.first, "without appearance the crossed IoU pairing must win");
}

// BoostTrack only: a detection that sits exactly on an established tracklet but
// scores below track_thresh must still be associated, because the DLO boost
// lifts its score. Every other algorithm drops it and reports nothing that
// frame.
void testConfidenceBoost()
{
    const int frames = 20;
    const int dip_frame = 9;

    auto counts = [&](TrackerType type) {
        Tracker tracker(type, defaultCfg());
        std::vector<size_t> reported;
        for (int f = 0; f < frames; ++f)
        {
            const float prob = (f == dip_frame) ? 0.45f : 0.9f;
            reported.push_back(tracker.update({Object(prob, 0, Rect(100, 100, 50, 50))}).size());
        }
        return reported;
    };

    const auto boosted = counts(TrackerType::BoostTrack);
    const auto plain = counts(TrackerType::OCSort);
    CHECK(boosted[dip_frame] == 1,
          "BoostTrack must rescue a sub-threshold detection that matches a tracklet");
    CHECK(plain[dip_frame] == 0,
          "without the confidence boost the sub-threshold detection is dropped");
    CHECK(boosted[frames - 1] == 1, "the boosted track must stay alive afterwards");
}

// DeepSort's cascade matches recently-seen tracks first, so a track that has
// been coasting can never steal a detection the fresh track can also explain.
// JDE solves the whole pool in a single pass, so on the identical input the
// stale track wins on cost instead. Both tracks carry the *same* embedding so
// appearance cannot break the tie — only the scheduling can.
void testCascadePriority()
{
    const std::vector<float> shared{1.0f, 0.0f, 0.0f, 0.0f};
    const Rect fresh_box(100, 100, 50, 50);
    const Rect stale_box(140, 100, 50, 50);
    const Rect ambiguous(125, 100, 50, 50);

    // Returns {detection went to the fresh track, detection went to the stale one}.
    auto owner = [&](TrackerType type) {
        Tracker tracker(type, defaultCfg());
        unsigned long long fresh_id = 0;
        for (int f = 0; f < 16; ++f)
        {
            std::vector<Object> objects;
            if (f < 5)
            {
                // Both objects visible: two tracks exist, both confirmed.
                objects.push_back(Object(0.9f, 0, fresh_box, shared));
                objects.push_back(Object(0.9f, 0, stale_box, shared));
            }
            else if (f < 15)
            {
                // Only the fresh one: the stale track starts coasting.
                objects.push_back(Object(0.9f, 0, fresh_box, shared));
            }
            else
            {
                // A single detection sitting between the two predicted boxes.
                // It overlaps the stale prediction more than the fresh one, so
                // a cost-only solver hands it to the stale track.
                objects.push_back(Object(0.9f, 0, ambiguous, shared));
            }

            for (const auto& t : tracker.update(objects))
            {
                const float centre = t.object.rect.x + t.object.rect.width / 2.0f;
                if (f == 0)
                {
                    fresh_id = (centre < 145.0f) ? t.track_id : fresh_id;  // 125 vs 165
                }
                if (f == 15)
                {
                    return std::make_pair(t.track_id == fresh_id, t.track_id != fresh_id);
                }
            }
        }
        return std::make_pair(false, false);
    };

    const auto cascaded = owner(TrackerType::DeepSort);
    const auto single_pass = owner(TrackerType::JDE);
    CHECK(cascaded.first && !cascaded.second,
          "DeepSort's cascade must hand the ambiguous detection to the fresh track");
    CHECK(!single_pass.first && single_pass.second,
          "JDE's single-pass assignment must hand it to the cheaper stale track");
}

// JDE gates track creation on high_thresh because it has no low-score rescue
// pass. DeepSort seeds a track from anything that clears track_thresh, so the
// same sub-high_thresh object becomes a reported track on its second frame.
void testHighThreshInitGate()
{
    const Rect near_box(100, 100, 50, 50);
    const Rect far_box(500, 500, 50, 50);

    auto counts = [&](TrackerType type) {
        Tracker tracker(type, defaultCfg());
        std::vector<size_t> reported;
        for (int f = 0; f < 6; ++f)
        {
            std::vector<Object> objects{Object(0.9f, 0, near_box)};
            if (f >= 3)
            {
                // track_thresh (0.5) <= 0.55 < high_thresh (0.6)
                objects.push_back(Object(0.55f, 0, far_box));
            }
            reported.push_back(tracker.update(objects).size());
        }
        return reported;
    };

    const auto jde = counts(TrackerType::JDE);
    const auto deepsort = counts(TrackerType::DeepSort);
    CHECK(jde[2] == 1 && jde[3] == 1 && jde[5] == 1,
          "JDE must never seed a track from a sub-high_thresh detection");
    CHECK(deepsort[3] == 1 && deepsort[4] == 2 && deepsort[5] == 2,
          "DeepSort must seed the sub-high_thresh object and confirm it on the next frame");
}

// Non-finite detections must never reach the output: they would poison the
// Kalman state of every track they touch.
void testInvalidDetections()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const TrackerType algos[] = {TrackerType::Sort, TrackerType::ByteTrack, TrackerType::OCSort,
                                 TrackerType::HybridSort, TrackerType::BoTSort,
                                 TrackerType::DeepOCSort, TrackerType::BoostTrack,
                                 TrackerType::DeepSort, TrackerType::JDE};
    for (TrackerType type : algos)
    {
        Tracker tracker(type, defaultCfg());
        bool poisoned = false;
        for (int f = 0; f < 10; ++f)
        {
            const std::vector<Object> objs{
                linearObject(100, 100, 5, 0, 50, 50, 0.9f, 0, f),
                Object(0.9f, 0, Rect(nan, 100, 50, 50)),
                Object(0.9f, 0, Rect(300, 100, inf, 50)),
                Object(nan, 0, Rect(500, 100, 50, 50)),
            };
            for (const auto& t : tracker.update(objs))
            {
                const Rect& r = t.object.rect;
                if (!std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.width) ||
                    !std::isfinite(r.height) || !std::isfinite(t.object.prob))
                {
                    poisoned = true;
                }
            }
        }
        CHECK(!poisoned, "non-finite detections must not reach the output");
    }
}

int main(int argc, char* argv[])
{
    (void)argc; (void)argv;

    const TrackerType algos[] = {TrackerType::Sort, TrackerType::ByteTrack, TrackerType::OCSort,
                                 TrackerType::HybridSort, TrackerType::BoTSort,
                                 TrackerType::DeepOCSort, TrackerType::BoostTrack,
                                 TrackerType::DeepSort, TrackerType::JDE};
    // Only these gate their output on min_hits; ByteTrack / BoT-Sort / DeepSort
    // / JDE report on activation instead.
    const TrackerType min_hits_algos[] = {TrackerType::Sort, TrackerType::OCSort,
                                          TrackerType::HybridSort, TrackerType::DeepOCSort,
                                          TrackerType::BoostTrack};
    const TrackerType confirmed_algos[] = {TrackerType::ByteTrack, TrackerType::DeepSort,
                                           TrackerType::JDE};
    const TrackerType reid_algos[] = {TrackerType::BoTSort, TrackerType::DeepOCSort,
                                      TrackerType::BoostTrack, TrackerType::DeepSort,
                                      TrackerType::JDE};
    const TrackerType gmc_algos[] = {TrackerType::BoTSort, TrackerType::DeepOCSort,
                                     TrackerType::BoostTrack};

    std::printf("=== motrack algorithm functional tests ===\n");
    for (TrackerType type : algos)
    {
        std::printf("[%s]\n", algoName(type));
        testSingleObject(type);
        testCrossing(type);
        testDropout(type);
        testChurn(type);
    }
    for (TrackerType type : min_hits_algos)
    {
        testMinHits(type);
    }
    for (TrackerType type : confirmed_algos)
    {
        testUnconfirmedGate(type);
    }
    for (TrackerType type : gmc_algos)
    {
        testMotionCompensation(type);
    }
    for (TrackerType type : reid_algos)
    {
        testAppearanceIdentity(type);
    }
    testConfidenceBoost();
    testCascadePriority();
    testHighThreshInitGate();
    testInvalidDetections();

    if (g_failures == 0)
    {
        std::printf("ALGO TESTS OK\n");
        return 0;
    }
    std::printf("ALGO TESTS FAILED: %d failure(s)\n", g_failures);
    return 1;
}
