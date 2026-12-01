/*
 * Copyright (C) Telecom SudParis
 * See LICENSE in top-level directory.
 */
/* Unit tests of SubArrayCache (eviction order, promotion to the hot segment, budget changes)
 * and of parseMemorySize. */

#include <cstdlib>

#include "pallas/utils/pallas_dbg.h"
#include "pallas/utils/pallas_log.h"
#include "pallas/utils/pallas_parameter_handler.h"
#include "pallas/utils/pallas_subarray_cache.h"

using pallas::CacheNode;
using pallas::CacheSegment;
using pallas::SubArrayCache;

static const size_t NODE_BYTES = 100;

/* Loads a node in the cache, like LinkedVector::ensure_loaded does. */
static void load(SubArrayCache& cache, CacheNode& node) {
  pallas_assert_always(node.array == nullptr);
  cache.makeRoom(NODE_BYTES);
  node.array = new uint64_t[1];
  cache.insert(&node, NODE_BYTES);
}

static bool loaded(const CacheNode& node) {
  return node.array != nullptr;
}

static void test_cache() {
  SubArrayCache cache(3 * NODE_BYTES);
  CacheNode a, b, c, d, e;

  load(cache, a);
  load(cache, b);
  load(cache, c);
  pallas_assert_always(cache.getLoadedBytes() == 3 * NODE_BYTES);
  pallas_assert_always(cache.getEvictions() == 0);

  // Accessing the most recently loaded node right after its load doesn't promote it.
  cache.touch(&c);
  pallas_assert_always(c.cache_segment == CacheSegment::Cold);

  // Accessing a node after other nodes were loaded promotes it.
  cache.touch(&a);
  pallas_assert_always(a.cache_segment == CacheSegment::Hot);

  // The cache is full: loading d evicts the least recently used cold node (b), not the hot one (a),
  // even though a was loaded first.
  load(cache, d);
  pallas_assert_always(!loaded(b) && !b.isCached());
  pallas_assert_always(loaded(a) && loaded(c) && loaded(d));
  pallas_assert_always(cache.getEvictions() == 1);
  pallas_assert_always(cache.getLoadedBytes() == 3 * NODE_BYTES);

  // Promote c: the hot segment (a, c) still fits in its budget (80% of 300 bytes).
  cache.touch(&c);
  pallas_assert_always(c.cache_segment == CacheSegment::Hot);
  pallas_assert_always(a.cache_segment == CacheSegment::Hot);

  // Loading e evicts the only cold node, d.
  load(cache, e);
  pallas_assert_always(!loaded(d));
  pallas_assert_always(loaded(a) && loaded(c) && loaded(e));

  // Shrinking the budget to one node: the hot segment keeps its most recently used node (c),
  // a is demoted, then the cold nodes are evicted.
  cache.setMaxBytes(NODE_BYTES);
  pallas_assert_always(loaded(c) && c.cache_segment == CacheSegment::Hot);
  pallas_assert_always(!loaded(a) && !loaded(e));
  pallas_assert_always(cache.getLoadedBytes() == NODE_BYTES);
  pallas_assert_always(cache.getEvictions() == 4);

  // When the cold segment is empty, the hot nodes are evicted.
  load(cache, b);
  pallas_assert_always(!loaded(c) && loaded(b));

  // remove() stops managing a node without freeing it.
  cache.remove(&b);
  pallas_assert_always(loaded(b) && !b.isCached());
  pallas_assert_always(cache.getLoadedBytes() == 0);
  cache.touch(&b);  // No effect on a node that isn't managed
  pallas_assert_always(!b.isCached());
  delete[] b.array;

  // A copy of a cache is empty, with the same budget.
  load(cache, d);
  SubArrayCache copy(cache);
  pallas_assert_always(copy.getMaxBytes() == cache.getMaxBytes());
  pallas_assert_always(copy.getLoadedBytes() == 0);
  cache.setMaxBytes(0);
  pallas_assert_always(!loaded(d));
}

static void test_parse_memory_size() {
  pallas_assert_always(pallas::parseMemorySize("1024") == 1024);
  pallas_assert_always(pallas::parseMemorySize("0") == 0);
  pallas_assert_always(pallas::parseMemorySize("12B") == 12);
  pallas_assert_always(pallas::parseMemorySize("4K") == 4ull << 10);
  pallas_assert_always(pallas::parseMemorySize("512M") == 512ull << 20);
  pallas_assert_always(pallas::parseMemorySize("8G") == 8ull << 30);
  pallas_assert_always(pallas::parseMemorySize("8GiB") == 8ull << 30);
  pallas_assert_always(pallas::parseMemorySize("8gb") == 8ull << 30);
  pallas_assert_always(pallas::parseMemorySize("8 G") == 8ull << 30);
  pallas_assert_always(pallas::parseMemorySize("2T") == 2ull << 40);
  pallas_assert_always(pallas::parseMemorySize("") == UINT64_MAX);
  pallas_assert_always(pallas::parseMemorySize("abc") == UINT64_MAX);
  pallas_assert_always(pallas::parseMemorySize("8X") == UINT64_MAX);
  pallas_assert_always(pallas::parseMemorySize("8Gx") == UINT64_MAX);
  pallas_assert_always(pallas::parseMemorySize("8BB") == UINT64_MAX);
  pallas_assert_always(pallas::parseMemorySize("99999999999T") == UINT64_MAX);  // Overflow
}

static void test_parameter_handler() {
  pallas::ParameterHandler handler;
  handler.setMaxMemory(42);
  pallas_assert_always(handler.getMaxMemory() == 42);
  // A copy keeps the budget, with an empty cache
  pallas::ParameterHandler copy = handler;
  pallas_assert_always(copy.getMaxMemory() == 42);

  setenv("PALLAS_MAX_MEMORY", "3M", 1);
  pallas::ParameterHandler from_env;
  pallas_assert_always(from_env.getMaxMemory() == 3ull << 20);
  from_env.setMaxMemory(0);
  from_env.loadRuntimeConfig();
  pallas_assert_always(from_env.getMaxMemory() == 3ull << 20);
  unsetenv("PALLAS_MAX_MEMORY");
}

int main() {
  test_cache();
  test_parse_memory_size();
  test_parameter_handler();
  return EXIT_SUCCESS;
}

/* -*-
   mode: cpp;
   c-file-style: "k&r";
   c-basic-offset 2;
   tab-width 2 ;
   indent-tabs-mode nil
   -*- */
