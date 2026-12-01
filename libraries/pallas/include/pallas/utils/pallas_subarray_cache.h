/*
 * Copyright (C) Telecom SudParis
 * See LICENSE in top-level directory.
 */
/** @file
 * Memory cache for the SubArrays of LinkedVector and LinkedDurationVector that are loaded from a trace.
 *
 * The cache is a segmented LRU with two segments:
 *  - newly loaded SubArrays enter the *cold* segment;
 *  - a cold SubArray that is accessed again, after other SubArrays were used, is promoted to the *hot* segment
 *    (consecutive accesses right after the load don't count);
 *  - when memory is needed, the least recently used cold SubArray is evicted first. Hot SubArrays are only
 *    evicted when the cold segment is empty.
 * The hot segment is limited to a fraction of the budget: beyond it, its least recently used SubArrays are
 * demoted to the cold segment, which gives them a second chance before being evicted.
 *
 * Unlike a FIFO queue, a SubArray that is used over and over (e.g. by successive calls to getSnapshotView)
 * stays in memory, and a large scan through the trace only flushes the cold segment.
 *
 * The lists are intrusive (the links are stored in the SubArrays), so every operation is O(1).
 * The cache is not thread-safe.
 */
#pragma once
#ifdef __cplusplus
#include <cstddef>
#include <cstdint>

namespace pallas {

/** Segment of the SubArrayCache a CacheNode belongs to. */
enum class CacheSegment : uint8_t {
  /** Not managed by the cache: either not loaded, or loaded and pinned (see LinkedVector::load_all_data). */
  None = 0,
  /** Loaded once, first candidate for eviction. */
  Cold = 1,
  /** Accessed again after being loaded. */
  Hot = 2,
};

/**
 * Loaded data of a SubArray and its links in the SubArrayCache.
 * The SubArrays of LinkedVector and LinkedDurationVector inherit from it.
 */
struct CacheNode {
  /** Array of elements. nullptr if the data is not loaded. */
  uint64_t* array = nullptr;
  /** Previous node in the cache segment (more recently used). */
  CacheNode* cache_prev = nullptr;
  /** Next node in the cache segment (less recently used). */
  CacheNode* cache_next = nullptr;
  /** Memory accounted for this node, in bytes. */
  size_t cache_bytes = 0;
  /** Segment this node is in. */
  CacheSegment cache_segment = CacheSegment::None;

  /** Returns whether this node is managed (and may be evicted) by the cache. */
  [[nodiscard]] bool isCached() const { return cache_segment != CacheSegment::None; }
};

/** Segmented LRU cache of the loaded SubArrays of a trace. See the file description. */
class SubArrayCache {
 public:
  /** Creates a cache that keeps at most `max_bytes` of loaded data. */
  explicit SubArrayCache(size_t max_bytes);
  /** Creates an *empty* cache with the same budget: the loaded SubArrays belong to `other` only.
   * This lets a ParameterHandler be copied (e.g. to store a trace with other parameters). */
  SubArrayCache(const SubArrayCache& other) : max_bytes(other.max_bytes) {}
  /** Forbidden: the SubArrays loaded in this cache would be lost. */
  SubArrayCache& operator=(const SubArrayCache&) = delete;

  /** Evicts SubArrays until `bytes` more bytes fit in the budget (or until the cache is empty). */
  void makeRoom(size_t bytes);

  /** Adds a freshly loaded node (whose array is set) to the cold segment. Does not evict anything. */
  void insert(CacheNode* node, size_t bytes);

  /** Records an access to a cached node: a cold node is promoted, a hot node becomes the most recently used. */
  void touch(CacheNode* node) {
    if (node->cache_segment == CacheSegment::Hot && hot.head == node)
      return;  // Fast path: already the most recently used node
    touchSlow(node);
  }

  /** Stops managing a node, without freeing its array. */
  void remove(CacheNode* node);

  /** Changes the budget, evicting SubArrays if the cache is now over it. */
  void setMaxBytes(size_t max_bytes);
  /** Returns the budget, in bytes. */
  [[nodiscard]] size_t getMaxBytes() const { return max_bytes; }
  /** Returns the amount of loaded data managed by the cache, in bytes. */
  [[nodiscard]] size_t getLoadedBytes() const { return cold.bytes + hot.bytes; }
  /** Returns the number of SubArrays evicted since the creation of the cache. */
  [[nodiscard]] size_t getEvictions() const { return evictions; }

 private:
  /** Doubly-linked list of nodes, from the most (head) to the least (tail) recently used. */
  struct List {
    CacheNode* head = nullptr;
    CacheNode* tail = nullptr;
    size_t bytes = 0;
    void pushFront(CacheNode* node);
    void unlink(CacheNode* node);
  };

  List cold;
  List hot;
  size_t max_bytes;
  size_t evictions = 0;

  /** Max amount of memory of the hot segment. */
  [[nodiscard]] size_t hotMaxBytes() const { return max_bytes - max_bytes / 5; }
  /** Evicts the least recently used node, from the cold segment if possible. */
  void evictOne();
  /** Demotes hot nodes to the cold segment until the hot segment fits in its budget. */
  void balance();
  void touchSlow(CacheNode* node);
};

}  // namespace pallas
#endif

/* -*-
   mode: c++;
   c-file-style: "k&r";
   c-basic-offset 2;
   tab-width 2 ;
   indent-tabs-mode nil
   -*- */
