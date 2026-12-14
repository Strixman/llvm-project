//===- kmp_cpu_domain.cpp - CPU domains for device root threads -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A CPU domain confines one root thread, and every worker that root creates,
// to a fixed set of CPUs. The offload host plugin creates one domain per
// CPU-group device: the device's root thread enters the domain once, then
// runs every target region of that device through the run entry, which gives
// each region a fresh initial-task data environment.
//
// The plugin finds the entries through one exported, versioned table,
// __kmpc_cpu_domain_interface. It passes the OpenMP device number, which it
// gets from libomptarget, when the root enters; libomp keeps no registry.
//
//===----------------------------------------------------------------------===//

#include "kmp.h"
#include "kmp_device_env.h"

#include <limits.h>
#include <stdlib.h>

#if KMP_CPU_DOMAINS_SUPPORTED

struct kmp_cpu_domain {
  kmp_affin_mask_t *mask; // CPUs of the domain
  kmp_affin_mask_t *root_mask; // the root's binding right after entry
  int num_cpus; // number of CPUs in mask
  int device_num; // OpenMP device number
  // The places of the global place list that lie inside the domain, if they
  // form a contiguous run that covers every CPU of the domain; else -1.
  int first_place;
  int last_place;
  // The root's initial-task state right after entry. Every target region
  // starts from it, so one region's changes never reach the next.
  kmp_internal_control_t initial_icvs;
  omp_allocator_handle_t initial_allocator;
  // The device's own OMP_NUM_THREADS list. The root team points to it, so
  // nested levels inside the device never use the host's list.
  kmp_nested_nthreads_t nested_nth;
  // The device's nteams-var and teams-thread-limit-var. Device scope: set at
  // entry, changed only by setters called on the device, kept across regions.
  int nteams;
  int teams_thread_limit;
  bool running; // the root is inside the run entry; owner-only
  // A root thread uses the domain. A domain whose root exited keeps its
  // pooled workers; a later root entering with the same CPUs reuses it.
  // Guarded by __kmp_forkjoin_lock.
  bool live;
  bool platform_admitted; // A mask alone cannot certify class identity.
  kmp_cpu_domain *next;
};

// Non-zero once any domain exists; lets the inquiry and fork paths skip all
// domain work when no domain is in use. Written under __kmp_forkjoin_lock,
// read with TCR_4.
int __kmp_cpu_domains_active = FALSE;
// Distinct domain CPUs outside the process start-up mask; they add to the
// processors counted for oversubscription.
int __kmp_cpu_domain_extra_procs = 0;
static kmp_affin_mask_t *__kmp_cpu_domain_extra_mask = nullptr;
// All domains, for cleanup. Guarded by __kmp_forkjoin_lock.
static kmp_cpu_domain *__kmp_cpu_domain_list = nullptr;
// Reserve before registering a root. A nonnegative count includes calls
// still preparing or entering. Minus one excludes them during hard pause.
// No lock may span initialization, root teardown or the helper join.
static std::atomic<int> domain_users{0};
namespace {
class DomainUse {
  bool held = false;

public:
  DomainUse() = default;
  DomainUse(const DomainUse &) = delete;
  DomainUse &operator=(const DomainUse &) = delete;
  bool acquire() {
    int count = domain_users.load();
    while (count >= 0 && count < INT_MAX) {
      if (domain_users.compare_exchange_weak(count, count + 1)) {
        held = true;
        return true;
      }
    }
    return false;
  }
  void transferToRoot() { held = false; }
  ~DomainUse() {
    if (held)
      --domain_users;
  }
};
} // namespace

// The affinity mask the process started with, saved only when libomp widens
// its full mask (KMP_AFFINITY=norespect); a hardware subset may later
// overwrite __kmp_affin_origMask with the widened mask.
static kmp_affin_mask_t *__kmp_cpu_domain_initial_mask = nullptr;

void __kmp_cpu_domain_save_initial_mask(const kmp_affin_mask_t *mask) {
  if (__kmp_cpu_domain_initial_mask == nullptr) {
    KMP_CPU_ALLOC(__kmp_cpu_domain_initial_mask);
    KMP_CPU_COPY(__kmp_cpu_domain_initial_mask, mask);
  }
}

// True if the process may use cpu without a platform module admitting it.
static bool __kmp_cpu_domain_cpu_in_job(int cpu) {
  return KMP_CPU_ISSET(cpu, __kmp_affin_fullMask) &&
         (__kmp_cpu_domain_initial_mask == nullptr ||
          KMP_CPU_ISSET(cpu, __kmp_cpu_domain_initial_mask));
}

// Called under __kmp_forkjoin_lock when the domain's root unregisters.
void __kmp_cpu_domain_retire(kmp_cpu_domain *d) {
  if (d->live) {
    d->live = false;
    --domain_users;
  }
}

bool __kmp_cpu_domain_begin_pause(void) {
  int expected = 0;
  return domain_users.compare_exchange_strong(expected, -1);
}

void __kmp_cpu_domain_end_pause(void) { domain_users.store(0); }

kmp_affin_mask_t *__kmp_cpu_domain_mask(kmp_cpu_domain *d) { return d->mask; }

int *__kmp_cpu_domain_teams_icv(int which) {
  if (!TCR_4(__kmp_cpu_domains_active))
    return nullptr;
  int gtid = __kmp_get_gtid();
  if (gtid < 0)
    return nullptr;
  kmp_cpu_domain *d = __kmp_threads[gtid]->th.th_domain;
  if (d == nullptr)
    return nullptr;
  return which ? &d->teams_thread_limit : &d->nteams;
}

// A device's value of a teams ICV: <name>_DEV_<n> > <name>_DEV > <name>_ALL,
// as the host parses <name>; 0 (the default) if none is set or the value is
// not a number. The host's unsuffixed <name> never applies to a device.
static int __kmp_cpu_domain_env_int(const char *name, int device_num) {
  const char *value = __kmpc_get_device_env(name, device_num);
  if (value == nullptr)
    return 0;
  char const *msg = nullptr;
  kmp_uint64 v = 0;
  __kmp_str_to_uint(value, &v, &msg);
  char *var = __kmp_str_format("%s_DEV", name);
  if (msg != nullptr) {
    KMP_WARNING(ParseSizeIntWarn, var, value, msg);
    v = 0;
  } else if (v < 1 || v > (kmp_uint64)__kmp_sys_max_nth) {
    KMP_WARNING(ParseSizeIntWarn, var, value,
                v < 1 ? KMP_I18N_STR(ValueTooSmall)
                      : KMP_I18N_STR(ValueTooLarge));
    v = v < 1 ? 1 : __kmp_sys_max_nth;
  }
  __kmp_str_free(&var);
  return (int)v;
}

bool __kmp_cpu_domain_has_places(kmp_cpu_domain *d) {
  return d->first_place >= 0;
}

void __kmp_cpu_domain_get_places(kmp_cpu_domain *d, int *first, int *last) {
  if (d->first_place >= 0) {
    *first = d->first_place;
    *last = d->last_place;
  } else {
    // No usable places: keep the default partition. __kmp_partition_places
    // never binds threads of such a domain to a place.
    *first = 0;
    *last = __kmp_affinity.num_masks - 1;
  }
}

int __kmp_cpu_domain_num_procs(kmp_info_t *th) {
  return th->th.th_domain ? th->th.th_domain->num_cpus : -1;
}

int __kmp_cpu_domain_device_num(kmp_info_t *th) {
  return th->th.th_domain ? th->th.th_domain->device_num : -1;
}

// The calling thread's place partition, numbered from the domain's first
// place, written to nums or nums64 if not null. A partition may wrap from the
// domain's last place to its first. Returns the number of places.
int __kmp_cpu_domain_partition(kmp_info_t *th, int *nums, kmp_int64 *nums64) {
  kmp_cpu_domain *d = th->th.th_domain;
  int first = th->th.th_first_place, last = th->th.th_last_place;
  if (d == nullptr || d->first_place < 0 || first < d->first_place ||
      first > d->last_place || last < d->first_place || last > d->last_place)
    return 0;
  int n = 0;
  for (int p = first;; p = (p == d->last_place) ? d->first_place : p + 1) {
    if (nums)
      nums[n] = p - d->first_place;
    if (nums64)
      nums64[n] = p - d->first_place;
    ++n;
    if (p == last)
      break;
  }
  return n;
}

bool __kmp_cpu_domain_place_view(kmp_info_t *th, int *base, int *count) {
  kmp_cpu_domain *d = th->th.th_domain;
  if (d == nullptr)
    return false;
  if (d->first_place >= 0) {
    *base = d->first_place;
    *count = d->last_place - d->first_place + 1;
  } else {
    *base = 0;
    *count = 0;
  }
  return true;
}

void __kmp_cpu_domain_select_init_mask(kmp_cpu_domain *d, int gtid,
                                       int isa_root, int *place,
                                       kmp_affin_mask_t **mask) {
  // Mirror __kmp_affinity_set_init_mask, with the domain's places and mask in
  // place of the whole place list and the full mask.
  const kmp_affinity_t *affinity = &__kmp_affinity;
  *place = KMP_PLACE_ALL;
  *mask = d->mask;
  if (d->first_place < 0)
    return; // no places: the domain mask only
  bool by_place;
  if (KMP_AFFINITY_NON_PROC_BIND) {
    if (affinity->type == affinity_none ||
        affinity->type == affinity_balanced) {
      *place = d->first_place; // the first place, with the whole domain mask
      return;
    }
    by_place = true;
  } else {
    by_place =
        isa_root && __kmp_nested_proc_bind.bind_types[0] != proc_bind_false;
  }
  if (by_place) {
    // Threads take the domain's places by team position; the root is thread
    // 0 and starts on the domain's first place.
    kmp_info_t *th = __kmp_threads[gtid];
    int n = d->last_place - d->first_place + 1;
    int tid = isa_root ? 0 : th->th.th_info.ds.ds_tid;
    *place = d->first_place + (tid + affinity->offset) % n;
    *mask = KMP_CPU_INDEX(affinity->masks, *place);
  }
}

void __kmp_cpu_domain_atfork_child(void) {
  // The child has no device root threads; it starts with no domains. The
  // parent's domain objects are not freed, like the rest of the parent's
  // runtime state after fork.
  __kmp_cpu_domains_active = FALSE;
  __kmp_cpu_domain_extra_procs = 0;
  __kmp_cpu_domain_extra_mask = nullptr;
  __kmp_cpu_domain_list = nullptr;
  domain_users.store(0);
  __kmp_cpu_domain_initial_mask = nullptr;
}

void __kmp_cpu_domain_cleanup(void) {
  kmp_cpu_domain *d = __kmp_cpu_domain_list;
  __kmp_cpu_domain_list = nullptr;
  __kmp_cpu_domains_active = FALSE;
  __kmp_cpu_domain_extra_procs = 0;
  if (__kmp_cpu_domain_initial_mask) {
    KMP_CPU_FREE(__kmp_cpu_domain_initial_mask);
    __kmp_cpu_domain_initial_mask = nullptr;
  }
  while (d) {
    kmp_cpu_domain *next = d->next;
    KMP_CPU_FREE(d->mask);
    KMP_CPU_FREE(d->root_mask);
    KMP_INTERNAL_FREE(d->nested_nth.nth);
    __kmp_free(d);
    d = next;
  }
  if (__kmp_cpu_domain_extra_mask) {
    KMP_CPU_FREE(__kmp_cpu_domain_extra_mask);
    __kmp_cpu_domain_extra_mask = nullptr;
  }
}

// Find the contiguous run of places that lies inside mask and covers it.
static void __kmp_cpu_domain_find_places(kmp_affin_mask_t *mask, int *first,
                                         int *last) {
  *first = *last = -1;
  int num_masks = (int)__kmp_affinity.num_masks;
  if (num_masks <= 0 || __kmp_affinity.masks == nullptr)
    return;
  kmp_affin_mask_t *covered;
  KMP_CPU_ALLOC(covered);
  KMP_CPU_ZERO(covered);
  int f = -1, l = -1;
  bool contiguous = true;
  for (int p = 0; p < num_masks; ++p) {
    kmp_affin_mask_t *pm = KMP_CPU_INDEX(__kmp_affinity.masks, p);
    bool any = false, inside = true;
    int c;
    KMP_CPU_SET_ITERATE(c, pm) {
      if (!KMP_CPU_ISSET(c, pm))
        continue;
      any = true;
      if (!KMP_CPU_ISSET(c, mask)) {
        inside = false;
        break;
      }
    }
    if (!any || !inside)
      continue;
    if (f < 0)
      f = p;
    else if (p != l + 1)
      contiguous = false;
    l = p;
    covered->bitwise_or(pm);
  }
  if (f >= 0 && contiguous && covered->is_equal(mask)) {
    *first = f;
    *last = l;
  }
  KMP_CPU_FREE(covered);
}

// Bind the calling thread to mask and check that the kernel applied exactly
// that set; a cpuset can silently shrink it. On failure, restore the old one.
bool __kmp_cpu_domain_owns_nested_nth(const kmp_nested_nthreads_t *list) {
  if (!TCR_4(__kmp_cpu_domains_active))
    return false;
  for (kmp_cpu_domain *d = __kmp_cpu_domain_list; d; d = d->next)
    if (list == &d->nested_nth)
      return true;
  return false;
}

static bool __kmp_cpu_domain_try_bind(kmp_affin_mask_t *mask) {
  kmp_affin_mask_t *old, *now;
  KMP_CPU_ALLOC(old);
  KMP_CPU_ALLOC(now);
  // Restore only a mask that was actually read.
  bool saved = __kmp_get_system_affinity(old, FALSE) == 0;
  bool ok = saved && __kmp_set_system_affinity(mask, FALSE) == 0 &&
            __kmp_get_system_affinity(now, FALSE) == 0 && now->is_equal(mask);
  if (!ok && saved)
    __kmp_set_system_affinity(old, FALSE);
  KMP_CPU_FREE(old);
  KMP_CPU_FREE(now);
  return ok;
}

static int __kmp_cpu_domain_prepare(void) {
  DomainUse use;
  if (!use.acquire())
    return KMP_CPU_DOMAIN_BUSY;
  // Initialize the runtime on a host thread. New threads inherit their
  // creator's CPU mask (and, on some platforms, its CPU class), so a domain
  // thread must not create runtime threads for the host. The hidden helper
  // threads are not started here: as without domains, the first hidden
  // helper task of a host thread starts them, and a domain thread never
  // does. Starting them early would count them against the process's CPUs
  // and could turn every wait passive (zero block time) before any of them
  // is needed.
  int gtid = __kmp_entry_gtid();
  if (__kmp_threads[gtid]->th.th_domain != nullptr)
    return KMP_CPU_DOMAIN_BUSY;
  if (!TCR_4(__kmp_init_parallel))
    __kmp_parallel_initialize();
  return KMP_CPU_DOMAIN_OK;
}

static int __kmp_cpu_domain_enter(int device_num, const int *cpus, int num_cpus,
                                  const unsigned char *admitted) {
  if (device_num < 0 || cpus == nullptr || num_cpus <= 0)
    return KMP_CPU_DOMAIN_INVALID;

  DomainUse use;
  if (!use.acquire())
    return KMP_CPU_DOMAIN_BUSY;
  int gtid = __kmp_entry_gtid(); // registers this thread as a root
  if (!TCR_4(__kmp_init_parallel))
    __kmp_parallel_initialize();
  __kmp_resume_if_soft_paused();

  if (!KMP_AFFINITY_CAPABLE())
    return KMP_CPU_DOMAIN_UNSUPPORTED;
  if (KMP_HIDDEN_HELPER_THREAD(gtid))
    return KMP_CPU_DOMAIN_BUSY;

  kmp_info_t *th = __kmp_threads[gtid];
  kmp_root_t *root = th->th.th_root;
  // Only a fresh root may enter: not inside a region, not already in a
  // domain, and with no workers yet (they would be outside the domain).
  if (root->r.r_uber_thread != th || root->r.r_active ||
      th->th.th_team->t.t_level != 0 || root->r.r_domain != nullptr ||
      root->r.r_hot_team->t.t_nproc > 1)
    return KMP_CPU_DOMAIN_BUSY;

  // CPU numbers can be sparse: bound them by the mask's capacity. The kernel
  // bind and read-back below reject CPUs that do not exist or are offline.
  int max_cpu = (int)(__kmp_affin_mask_size * CHAR_BIT);
  kmp_affin_mask_t *mask;
  KMP_CPU_ALLOC(mask);
  KMP_CPU_ZERO(mask);
  int distinct = 0;
  bool platform_admitted = false;
  for (int i = 0; i < num_cpus; ++i) {
    // A CPU outside the mask the process started with is used only if a
    // platform module admitted that CPU: libomp never widens a job's
    // allocation on its own.
    if (cpus[i] < 0 || cpus[i] >= max_cpu ||
        (!__kmp_cpu_domain_cpu_in_job(cpus[i]) &&
         !(admitted != nullptr && admitted[i] != 0))) {
      KMP_CPU_FREE(mask);
      return KMP_CPU_DOMAIN_INVALID;
    }
    if (admitted && admitted[i])
      platform_admitted = true;
    if (!KMP_CPU_ISSET(cpus[i], mask)) {
      KMP_CPU_SET(cpus[i], mask);
      ++distinct;
    }
  }

  // The device's thread-count list, parsed before anything is published:
  // OMP_NUM_THREADS_DEV_<n> > _DEV > _ALL, parsed like OMP_NUM_THREADS; else
  // the domain size. A bad list is ignored with the parser's warning. The
  // host's list never applies inside.
  kmp_nested_nthreads_t list = {nullptr, 0, 0};
  const char *value = __kmpc_get_device_env("OMP_NUM_THREADS", device_num);
  if (!value || __kmp_parse_nested_num_threads_list("OMP_NUM_THREADS_DEV",
                                                    value, &list) <= 0) {
    if (list.nth == nullptr) {
      list.nth = (int *)KMP_INTERNAL_MALLOC(sizeof(int));
      if (list.nth == nullptr) {
        KMP_CPU_FREE(mask);
        return KMP_CPU_DOMAIN_NO_MEMORY;
      }
      list.size = 1;
    }
    list.used = 1;
    list.nth[0] = 0;
  }
  for (int j = 0; j < list.used && list.nth[j] == 0; ++j)
    list.nth[j] = distinct; // a leading empty entry: the default
  int nteams = __kmp_cpu_domain_env_int("OMP_NUM_TEAMS", device_num);
  int teams_thread_limit =
      __kmp_cpu_domain_env_int("OMP_TEAMS_THREAD_LIMIT", device_num);

  kmp_cpu_domain *fresh =
      (kmp_cpu_domain *)__kmp_allocate(sizeof(kmp_cpu_domain));
  int *old_list = nullptr;

  __kmp_acquire_bootstrap_lock(&__kmp_forkjoin_lock);
  // One live root per device. A platform admission is not a class
  // identity. Require teardown before replacing such a root, even if the
  // requested CPUs match a parked pool. Check before changing affinity.
  kmp_cpu_domain *d = nullptr;
  bool busy = false;
  for (kmp_cpu_domain *r = __kmp_cpu_domain_list; r; r = r->next) {
    if (r->live && r->device_num == device_num) {
      busy = true;
      break;
    }
    if (!r->mask->is_equal(mask))
      continue;
    if (r->platform_admitted || platform_admitted) {
      busy = true;
      break;
    }
    if (!r->live && !d)
      d = r;
  }
  if (busy || !__kmp_cpu_domain_try_bind(mask)) {
    __kmp_release_bootstrap_lock(&__kmp_forkjoin_lock);
    __kmp_free(fresh);
    KMP_CPU_FREE(mask);
    KMP_INTERNAL_FREE(list.nth);
    return busy ? KMP_CPU_DOMAIN_BUSY : KMP_CPU_DOMAIN_INVALID;
  }
  if (d != nullptr) {
    old_list = d->nested_nth.nth;
  } else {
    d = fresh;
    fresh = nullptr;
    d->mask = mask;
    mask = nullptr;
    KMP_CPU_ALLOC(d->root_mask);
    d->num_cpus = distinct;
    d->platform_admitted = platform_admitted;
    __kmp_cpu_domain_find_places(d->mask, &d->first_place, &d->last_place);
    if (__kmp_cpu_domain_extra_mask == nullptr) {
      KMP_CPU_ALLOC(__kmp_cpu_domain_extra_mask);
      KMP_CPU_ZERO(__kmp_cpu_domain_extra_mask);
    }
    int c;
    KMP_CPU_SET_ITERATE(c, d->mask) {
      if (KMP_CPU_ISSET(c, d->mask) &&
          !KMP_CPU_ISSET(c, __kmp_affin_fullMask) &&
          !KMP_CPU_ISSET(c, __kmp_cpu_domain_extra_mask)) {
        KMP_CPU_SET(c, __kmp_cpu_domain_extra_mask);
        TCW_4(__kmp_cpu_domain_extra_procs, __kmp_cpu_domain_extra_procs + 1);
      }
    }
    d->next = __kmp_cpu_domain_list;
    __kmp_cpu_domain_list = d;
  }
  d->device_num = device_num;
  d->nested_nth = list;
  d->nteams = nteams;
  d->teams_thread_limit = teams_thread_limit;
  d->running = false;
  d->live = true;
  use.transferToRoot();
  root->r.r_domain = d;
  th->th.th_domain = d;
  TCW_4(__kmp_cpu_domains_active, TRUE);
  __kmp_release_bootstrap_lock(&__kmp_forkjoin_lock);
  if (fresh)
    __kmp_free(fresh);
  if (mask)
    KMP_CPU_FREE(mask);
  KMP_INTERNAL_FREE(old_list); // no team uses a retired domain's list

  // Bind the root to the domain now, so serial code runs there too.
  root->r.r_affinity_assigned = FALSE;
  __kmp_assign_root_init_mask();
  KMP_CPU_COPY(d->root_mask, th->th.th_affin_mask);

  root->r.r_root_team->t.t_nested_nth = &d->nested_nth;
  root->r.r_hot_team->t.t_nested_nth = &d->nested_nth;
  __kmp_set_num_threads(d->nested_nth.nth[0], gtid);
  if (d->nested_nth.used > 1 && !__kmp_dflt_max_active_levels_set)
    __kmp_set_max_active_levels(gtid, KMP_MAX_ACTIVE_LEVELS_LIMIT);
  copy_icvs(&d->initial_icvs, &th->th.th_current_task->td_icvs);
  d->initial_allocator = th->th.th_def_allocator;
  return KMP_CPU_DOMAIN_OK;
}

// Restore the root's initial-task state and binding.
static void __kmp_cpu_domain_reset_root(kmp_info_t *th, kmp_root_t *root,
                                        kmp_cpu_domain *d) {
  kmp_taskdata_t *task = th->th.th_current_task;
  kmp_internal_control_t *next = task->td_icvs.next;
  copy_icvs(&task->td_icvs, &d->initial_icvs);
  task->td_icvs.next = next;
  th->th.th_def_allocator = d->initial_allocator;
  th->th.th_set_nproc = 0;
  th->th.th_set_proc_bind = proc_bind_default;
  if (th->th.th_set_nested_nth) { // a pending num_threads list clause
    KMP_INTERNAL_FREE(th->th.th_set_nested_nth);
    th->th.th_set_nested_nth = nullptr;
    th->th.th_set_nested_nth_sz = 0;
  }
  root->r.r_root_team->t.t_nested_nth = &d->nested_nth;
  if (!KMP_CPU_EQUAL(th->th.th_affin_mask, d->root_mask)) {
    root->r.r_affinity_assigned = FALSE;
    __kmp_assign_root_init_mask();
  }
}

static int __kmp_cpu_domain_run(void (*fn)(void *), void *arg) {
  int gtid = __kmp_get_gtid();
  if (gtid < 0 || fn == nullptr)
    return KMP_CPU_DOMAIN_INVALID;
  kmp_info_t *th = __kmp_threads[gtid];
  kmp_root_t *root = th->th.th_root;
  kmp_cpu_domain *d = root->r.r_domain;
  // d->running catches a call from inside fn, where the root is serial and
  // at level 0 but its region is still running.
  if (d == nullptr || root->r.r_uber_thread != th || root->r.r_active ||
      th->th.th_team->t.t_level != 0 || d->running)
    return KMP_CPU_DOMAIN_BUSY;
  d->running = true;
  __kmp_cpu_domain_reset_root(th, root, d);
  // The region's tasks must finish before the region does: the next region
  // reuses this implicit task.
  __kmpc_taskgroup(nullptr, gtid);
  fn(arg);
  __kmpc_end_taskgroup(nullptr, gtid);
  __kmp_cpu_domain_reset_root(th, root, d);
  d->running = false;
  return KMP_CPU_DOMAIN_OK;
}

static int __kmp_cpu_domain_thread_device_num(void) {
  int gtid = __kmp_get_gtid();
  return gtid < 0 ? -1 : __kmp_cpu_domain_device_num(__kmp_threads[gtid]);
}

static int __kmp_cpu_domain_cpu_allowed(int cpu) {
  if (!TCR_4(__kmp_init_middle) || !KMP_AFFINITY_CAPABLE() || cpu < 0 ||
      cpu >= (int)(__kmp_affin_mask_size * CHAR_BIT))
    return 0;
  return __kmp_cpu_domain_cpu_in_job(cpu);
}

#else // KMP_CPU_DOMAINS_SUPPORTED

static int __kmp_cpu_domain_prepare(void) { return KMP_CPU_DOMAIN_UNSUPPORTED; }

static int __kmp_cpu_domain_enter(int, const int *, int,
                                  const unsigned char *) {
  return KMP_CPU_DOMAIN_UNSUPPORTED;
}

static int __kmp_cpu_domain_run(void (*)(void *), void *) {
  return KMP_CPU_DOMAIN_UNSUPPORTED;
}

static int __kmp_cpu_domain_thread_device_num(void) { return -1; }

static int __kmp_cpu_domain_cpu_allowed(int) { return 0; }

#endif // KMP_CPU_DOMAINS_SUPPORTED

// The spin time of OpenMP waits, normalized to microseconds: kmp_get_blocktime
// answers in the unit KMP_BLOCKTIME was given in.
static int __kmp_cpu_domain_wait_time_us(void) {
  if (!TCR_4(__kmp_init_serial))
    __kmp_serial_initialize();
  int bt = __kmp_dflt_blocktime;
  if (bt == KMP_MAX_BLOCKTIME)
    return -1;
#ifdef KMP_ADJUST_BLOCKTIME
  if (__kmp_zero_bt && !__kmp_env_blocktime)
    return 0;
#endif
  return bt < 0 ? 0 : bt;
}

static size_t __kmp_cpu_domain_stack_size(void) {
  if (!TCR_4(__kmp_init_serial))
    __kmp_serial_initialize();
  return __kmp_stksize;
}

const kmp_cpu_domain_interface_t __kmpc_cpu_domain_interface = {
    KMP_CPU_DOMAIN_INTERFACE_VERSION,
    (kmp_uint32)sizeof(kmp_cpu_domain_interface_t),
    reinterpret_cast<void *>(&__kmpc_fork_call),
    __kmp_cpu_domain_prepare,
    __kmp_cpu_domain_enter,
    __kmp_cpu_domain_run,
    __kmp_cpu_domain_thread_device_num,
    __kmp_cpu_domain_wait_time_us,
    __kmp_cpu_domain_stack_size,
    __kmp_cpu_domain_cpu_allowed};
