/*
 * Copyright (C) Telecom SudParis
 * See LICENSE in top-level directory.
 */

#include <cstdlib>

#include "pallas/utils/pallas_subarray_cache.h"
#include "pallas/utils/pallas_dbg.h"
#include "pallas/utils/pallas_log.h"

namespace pallas {

void SubArrayCache::List::pushFront(CacheNode* node) {
  node->cache_prev = nullptr;
  node->cache_next = head;
  if (head)
    head->cache_prev = node;
  head = node;
  if (tail == nullptr)
    tail = node;
  bytes += node->cache_bytes;
}

void SubArrayCache::List::unlink(CacheNode* node) {
  if (node->cache_prev)
    node->cache_prev->cache_next = node->cache_next;
  else
    head = node->cache_next;
  if (node->cache_next)
    node->cache_next->cache_prev = node->cache_prev;
  else
    tail = node->cache_prev;
  node->cache_prev = nullptr;
  node->cache_next = nullptr;
  bytes -= node->cache_bytes;
}

SubArrayCache::SubArrayCache(size_t max_bytes) : max_bytes(max_bytes) {}

void SubArrayCache::makeRoom(size_t bytes) {
  while (getLoadedBytes() > 0 && getLoadedBytes() + bytes > max_bytes)
    evictOne();
}

void SubArrayCache::insert(CacheNode* node, size_t bytes) {
  pallas_assert(!node->isCached());
  pallas_assert(node->array != nullptr);
  node->cache_bytes = bytes;
  node->cache_segment = CacheSegment::Cold;
  cold.pushFront(node);
}

void SubArrayCache::touchSlow(CacheNode* node) {
  switch (node->cache_segment) {
  case CacheSegment::None:
    return;  // Pinned or not loaded: not managed by the cache
  case CacheSegment::Cold:
    // Accesses right after the load (e.g. a binary search in the SubArray) are part of the same use:
    // only promote it if other SubArrays were loaded or used in the meantime.
    if (cold.head == node)
      return;
    cold.unlink(node);
    node->cache_segment = CacheSegment::Hot;
    hot.pushFront(node);
    balance();
    return;
  case CacheSegment::Hot:
    hot.unlink(node);
    hot.pushFront(node);
    return;
  }
}

void SubArrayCache::remove(CacheNode* node) {
  if (node->cache_segment == CacheSegment::Cold)
    cold.unlink(node);
  else if (node->cache_segment == CacheSegment::Hot)
    hot.unlink(node);
  node->cache_segment = CacheSegment::None;
  node->cache_bytes = 0;
}

void SubArrayCache::evictOne() {
  CacheNode* victim = cold.tail ? cold.tail : hot.tail;
  if (victim == nullptr)
    return;
  remove(victim);
  delete[] victim->array;
  victim->array = nullptr;
  evictions++;
}

void SubArrayCache::balance() {
  // Keep the most recently used hot node in the hot segment, even if it is bigger than the budget.
  while (hot.bytes > hotMaxBytes() && hot.tail != hot.head) {
    CacheNode* demoted = hot.tail;
    hot.unlink(demoted);
    demoted->cache_segment = CacheSegment::Cold;
    cold.pushFront(demoted);
  }
}

void SubArrayCache::setMaxBytes(size_t new_max_bytes) {
  max_bytes = new_max_bytes;
  balance();
  makeRoom(0);
}

}  // namespace pallas

/* -*-
   mode: c++;
   c-file-style: "k&r";
   c-basic-offset 2;
   tab-width 2 ;
   indent-tabs-mode nil
   -*- */
