// macOS observation lives in the parent, outside the process being timed.
// Compile against the local SDK instead of assuming offsets or a timebase.
#include <errno.h>
#include <libproc.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <sys/resource.h>

int read_usage(int pid, uint64_t out[4]) {
    mach_timebase_info_data_t tb;
    struct rusage_info_v6 info = {0};
    if (mach_timebase_info(&tb) != KERN_SUCCESS || tb.denom == 0)
        return EINVAL;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V6, (rusage_info_t *)&info) != 0)
        return errno ? errno : EIO;
    // The task totals include its worker threads. The p-prefixed counters
    // cover a subset of that total and should never be added a second time.
    __uint128_t ticks = (__uint128_t)info.ri_user_time + info.ri_system_time;
    out[0] = info.ri_energy_nj;
    out[1] = (uint64_t)(ticks * tb.numer / tb.denom);
    out[2] = info.ri_instructions;
    out[3] = info.ri_cycles;
    return 0;
}
