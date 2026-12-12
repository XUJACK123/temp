/* Feed one simulated case to the unchanged firmware state machine at 2 ms. */
#include "startup_control.h"
#include "algorithm/history_getup.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    const int trace = argc == 2 && !strcmp(argv[1], "--ready-stream");
    if (argc != 1 && !trace) return 2;
    StartupControl state = {0};
    int active_ms = -1, handoff_ms = -1, stop_ms = -1, completed_ms = -1;
    int streak_start = -1, peak_ms = 0, last_ms = -1;
    float row[18];
    for (int t = 0; fread(row, sizeof(float), 18, stdin) == 18; t += 2) {
        if (trace && (!row[17] || !row[16])) {
            if (putchar(0) == EOF) return 1;
            continue;
        }
        if (!row[17]) break;
        if (!row[16]) continue;
        if (active_ms < 0) active_ms = t;
        RlMeasurement m = {0};
        HistoryPose pose;
        memcpy(m.q, row+4, sizeof(float)*6);
        memcpy(m.omega, row+10, sizeof(float)*3);
        m.velocity[0] = row[13];
        int valid = row[15] && history_getup_pose(&m, row, &pose);
        int ready = valid && history_getup_ready(&m, &pose, row[14]);
        if (trace) {
            if (putchar(ready ? 1 : 0) == EOF) return 1;
            continue;
        }
        last_ms = t;
        if (ready) {
            if (streak_start < 0) streak_start = t;
            if (t-streak_start > peak_ms) peak_ms=t-streak_start;
        } else {
            streak_start = -1;
        }
        startup_step(&state, t, true, ready, ready, true);
        if (state.phase==STARTUP_HANDOFF && handoff_ms<0) handoff_ms=t;
        if (state.completed) { completed_ms=t; break; }
        if (state.phase==STARTUP_FAILED) { stop_ms=t; break; }
    }
    if (!trace) printf("%d %d %d %d %d %d %d\n",active_ms,handoff_ms,stop_ms,completed_ms,
           peak_ms,last_ms,state.failure);
    return ferror(stdin) ? 1 : 0;
}
