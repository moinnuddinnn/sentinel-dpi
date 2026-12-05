// Offline CPU extension for event-time aggregation. Inputs belong to one authorized domain.
#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <utility>
#include <vector>

using Edge = std::pair<std::int64_t, double>;
using History = std::deque<Edge>;

static double mean(const History& history, std::int64_t now) {
    double sum = 0;
    std::size_t n = 0;
    for (auto it = history.rbegin(); it != history.rend() && n < 12; ++it) {
        if (now - it->first > 1800) break;
        sum += it->second;
        ++n;
    }
    return n ? sum / n : 0;
}

extern "C" int sentinel_pool(std::size_t n, const std::int64_t* time, const std::int64_t* inst,
                            const std::int64_t* device, const double* pressure, double* out) {
    if (!time || !inst || !device || !pressure || !out) return 1;
    try {
        std::map<std::pair<std::int64_t,std::int64_t>, History> devices;
        std::map<std::int64_t, History> institutions;
        auto append=[](History& h, Edge e) { h.push_back(e); if(h.size()>12) h.pop_front(); };
        for (std::size_t start=0; start<n;) {
            if (time[start]<0 || (start && time[start]<time[start-1])) return 2;
            std::size_t end=start+1;
            while (end<n && time[end]==time[start]) ++end;
            // Simultaneous observations must not see one another.
            for (std::size_t i=start; i<end; ++i) {
                if (!(pressure[i]>=0 && pressure[i]<=1)) return 3;
                out[2*i]=mean(devices[{inst[i],device[i]}],time[i]);
                out[2*i+1]=mean(institutions[inst[i]],time[i]);
            }
            for (std::size_t i=start; i<end; ++i) {
                Edge e{time[i],pressure[i]};
                append(devices[{inst[i],device[i]}],e);
                append(institutions[inst[i]],e);
            }
            start=end;
        }
    } catch (...) { return 4; }
    return 0;
}

