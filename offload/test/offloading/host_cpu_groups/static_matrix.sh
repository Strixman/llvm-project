#!/bin/bash
# Link matrix for LIBOMPTARGET_HOST_CPU_GROUPS with shared and static libomp.
#
# Usage: static_matrix.sh <clang> <libomp.so dir> <libomp.a dir>
#                         <libomptarget dir> <work dir>
#
# Each case links one small offload program, then runs it with one group made
# of the first CPU of this process. A case passes if the plugin either refuses
# the groups at start (no device, the refusal message) or publishes them while
# only one copy of libomp is in the process. Publishing groups while the
# program carries its own libomp and libomp.so is loaded as well is a mixed
# runtime: MIXED, exit status 1. The one exception is a stripped program that
# links libomp.a with lld: neither the dynamic symbols nor a symbol table show
# its copy, so it is reported as MIXED-DOCUMENTED (unsupported, see the docs)
# and does not fail the matrix.
set -u
CC=$1 SHARED=$2 STATIC=$3 TARGET=$4 OUT=$5
mkdir -p "$OUT"
triple=$("$CC" -print-target-triple)
cpu=$(awk '/^Cpus_allowed_list/ {split($2, a, "[-,]"); print a[1]}' \
  /proc/self/status)
cat >"$OUT/smoke.c" <<'EOF'
#include <omp.h>
#include <stdio.h>
int main(void) {
  int n = omp_get_num_devices();
  printf("devices %d\n", n);
  for (int i = 0; i < n; ++i)
    printf("uid %d %s\n", i, omp_get_uid_from_device(i));
  if (n > 0) {
    int on_host = 1, sum = 0;
#pragma omp target device(0) map(tofrom : on_host, sum)
    {
      on_host = omp_is_initial_device();
#pragma omp parallel for reduction(+ : sum)
      for (int i = 1; i <= 100; ++i)
        sum += i;
    }
    printf("offloaded %d sum %d\n", !on_host, sum);
  }
  return 0;
}
EOF
base=(-O1 -fopenmp "-fopenmp-targets=$triple" -L"$TARGET" -Wl,-rpath,"$TARGET"
  -Wl,-rpath,"$SHARED" -Wl,--device-compiler=-fuse-ld=lld)
static=(-L"$STATIC" -static-openmp)
declare -A cases=(
  [shared-bfd]="-fuse-ld=bfd -L$SHARED"
  [shared-lld]="-fuse-ld=lld -L$SHARED"
  [shared-lld-lto]="-fuse-ld=lld -flto -L$SHARED"
  [static-bfd]="-fuse-ld=bfd ${static[*]}"
  [static-bfd-rdynamic]="-fuse-ld=bfd -rdynamic ${static[*]}"
  [static-bfd-gc]="-fuse-ld=bfd -ffunction-sections -Wl,--gc-sections ${static[*]}"
  [static-bfd-asneeded]="-fuse-ld=bfd -Wl,--as-needed ${static[*]}"
  [static-lld]="-fuse-ld=lld ${static[*]}"
  [static-lld-rdynamic]="-fuse-ld=lld -rdynamic ${static[*]}"
  [static-lld-gc]="-fuse-ld=lld -ffunction-sections -Wl,--gc-sections ${static[*]}"
  [static-lld-asneeded]="-fuse-ld=lld -Wl,--as-needed ${static[*]}"
  [static-lld-lto]="-fuse-ld=lld -flto ${static[*]}"
  [static-bfd-stripped]="-fuse-ld=bfd -s ${static[*]}"
  [static-lld-stripped]="-fuse-ld=lld -s ${static[*]}"
)
bad=0
for name in $(printf '%s\n' "${!cases[@]}" | sort); do
  exe=$OUT/$name
  # shellcheck disable=SC2086
  if ! timeout 120 "$CC" "${base[@]}" ${cases[$name]} "$OUT/smoke.c" -o "$exe" \
      >"$exe.build" 2>&1; then
    echo "$name: BUILD-FAILED"; sed 's/^/  /' "$exe.build"; bad=1; continue
  fi
  # A stripped program has no symbol table; use the copy linked without -s.
  own=$(nm "${exe%-stripped}" 2>/dev/null | grep -c ' [TtWw] __kmpc_fork_call$')
  out=$(LD_LIBRARY_PATH="$SHARED:$TARGET" LIBOMPTARGET_HOST_CPU_GROUPS="g:$cpu" \
    timeout 60 "$exe" 2>&1)
  rc=$?
  loaded=$(LD_LIBRARY_PATH="$SHARED:$TARGET" ldd "$exe" | grep -c 'libomp\.so')
  if grep -q 'needs the shared libomp this program uses' <<<"$out" &&
     grep -q '^devices 0$' <<<"$out"; then
    verdict=REFUSED
  elif grep -q "^uid 0 .*-cpugroup-g$" <<<"$out" && [[ $rc == 0 ]]; then
    if [[ $own -eq 0 || $loaded -eq 0 ]]; then verdict=GROUPS
    elif [[ $name == static-lld-stripped ]]; then verdict=MIXED-DOCUMENTED
    else verdict=MIXED; bad=1; fi
  else
    verdict=UNEXPECTED; bad=1
  fi
  echo "$name: $verdict (program libomp copies $own, libomp.so loaded $loaded, exit $rc)"
  sed 's/^/  /' <<<"$out"
done
exit $bad
