/*
 * Copyright (C) Telecom SudParis
 * See LICENSE in top-level directory.
 */
/** \mainpage Pallas C/C++ Documentation
 * This is the documentation page for the Pallas C/C++ API.
 * If you are looking for a global explanation of the Pallas ecosystem,
 * you can go look at <a href="https://pallas.gitlabpages.inria.fr/pallas/#/">the documentation</a>.
 */
/** @file
 * The main file of Pallas. Here are defined the most basic elements of the trace
 * (Tokens, Events, Sequences and Loops), as well as Threads, representing an execution stream.
 */
#pragma once

#include <pthread.h>

#include "pallas_config.h"
#include "utils/pallas_dbg.h"
#include "utils/pallas_linked_vector.h"
#include "utils/pallas_timestamp.h"

#ifdef __cplusplus
#include <cstdint>
#include <cstring>
#include <map>
#include <ankerl/unordered_dense.h>

#else
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#endif

/**
 * A simple alias to make some code clearer. We use uint8 because they're the size of a byte.
 */
typedef C_CXX(uint8_t, std::byte) byte;

#ifdef __cplusplus
namespace pallas {
#endif


/**
 * A trace is composed of basic units called tokens.
 * A token is either:
 *   - an event
 *   - a sequence (ie a list of tokens)
 *   - a loop (a repetition of sequences)
 */

/**
 * Enumeration of token types
 */
enum TokenType { TypeInvalid = 0, TypeEvent = 1, TypeSequence = 2, TypeLoop = 3 };

/**
 * Match numerical token type with a character
 * TypeInvalid = 'I'
 * TypeEvent = 'E'
 * TypeSequence = 'S'
 * TypeLoop = 'L'
 * 'U' otherwise
 */
#define PALLAS_TOKEN_TYPE_C(t)       \
  ((t).type) == TypeInvalid    ? 'I' \
  : ((t).type) == TypeEvent    ? 'E' \
  : ((t).type) == TypeSequence ? 'S' \
  : ((t).type) == TypeLoop     ? 'L' \
                               : 'U'

/**
 * Useful macros
 */
#define PALLAS_TOKEN_ID_INVALID 0x3fffffff

#define PALLAS_INDEX_INVALID UINT32_MAX

/**
 * Definition of the type for a token ID
 */
typedef uint32_t TokenId;

/**
 * Most basic element representing Events, Loops or Sequences in Pallas.
 */
typedef struct Token {
    enum TokenType type: 2; /**< Type of our Token. */
    TokenId id: 30; /**< ID of our Token. */
#ifdef __cplusplus
    /**
     * Construct a Token.
     * @param type Type of the Token.
     * @param id ID of the Token.
     */
    Token(TokenType type, uint32_t id);
    /**
     * Construct an Invalid Token.
     */
    Token();

   public:
    /** Checks for equality between Tokens.
     * @param other Token to check for equality.
     * @return Boolean indicating if the Tokens are equals.
     */
    bool operator==(const Token& other) const;
    bool operator!=(const Token& other) const;
    /** Checks for ordering between Tokens. Absolute order is decided first on type then on id.
     * @param other Token to check for ordering.
     * @return Boolean indicating if this < other.
     */
    bool operator<(const Token& other) const;
    /** Returns true if the Token is a Sequence or a Loop. */
    [[nodiscard]] bool isIterable() const;
    [[nodiscard]] bool isValid() const;
#endif
} Token;

extern const Token INVALID_TOKEN;

/** Creates a Token for an Event. */
#define PALLAS_EVENT_ID(i) PALLAS(Token)(PALLAS(TypeEvent), i)
/** Creates a Token for a Sequence. */
#define PALLAS_SEQUENCE_ID(i) PALLAS(Token)(PALLAS(TypeSequence), i)
/** Creates a Token for a Loop. */
#define PALLAS_LOOP_ID(i) PALLAS(Token)(PALLAS(TypeLoop), i)

/**
 * Enumeration of event types
 */
enum EventType {
    PALLAS_BLOCK_START,
    PALLAS_BLOCK_END,
    PALLAS_SINGLETON,
};

/**
 * Enumeration of the different events that are recorded by Pallas
 */
enum Record {
    PALLAS_EVENT_INVALID = 0,
    PALLAS_EVENT_MEASUREMENT_ON_OFF = 1, /**< Signals where the measurement system turned measurement on or off. */
    PALLAS_EVENT_ENTER = 2, /**< Indicates that the program enters a code region. */
    PALLAS_EVENT_LEAVE = 3, /**< Indicates that the program leaves a code region. */
    PALLAS_EVENT_MPI_SEND = 4, /**< Indicates that an MPI send operation was initiated (MPI_SEND).  */
    PALLAS_EVENT_MPI_ISEND = 5, /**< Indicates that a non-blocking MPI send operation was initiated (MPI_ISEND). */
    PALLAS_EVENT_MPI_ISEND_COMPLETE = 6, /**< Indicates the completion of a non-blocking MPI send operation.  */
    PALLAS_EVENT_MPI_IRECV_REQUEST = 7, /**< Indicates that a non-blocking MPI receive operation was initiated (MPI_IRECV). */
    PALLAS_EVENT_MPI_RECV = 8, /**< Indicates that an MPI message was received (MPI_RECV).   */
    PALLAS_EVENT_MPI_IRECV = 9, /**< Indicates the completion of a non-blocking MPI receive operation completed (MPI_IRECV).  */
    PALLAS_EVENT_MPI_REQUEST_TEST = 10, /**< This event appears if the program tests if a request has already completed but the test failed. */
    PALLAS_EVENT_MPI_REQUEST_CANCELLED = 11, /**< This event appears if the program canceled a request. */
    PALLAS_EVENT_MPI_COLLECTIVE_BEGIN = 12, /**< An MpiCollectiveBegin record marks the start of an MPI collective operation (MPI_GATHER, MPI_SCATTER etc.). */
    PALLAS_EVENT_MPI_COLLECTIVE_END = 13, /**< Marks the end of an MPI collective */
    PALLAS_EVENT_OMP_FORK = 14, /**< Marks that an OpenMP Thread forks a thread team. */
    PALLAS_EVENT_OMP_JOIN = 15, /**< Marks that a team of threads is joint and only the master thread continues execution. */
    PALLAS_EVENT_OMP_ACQUIRE_LOCK = 16, /**< Marks that a thread acquires an OpenMP lock. */
    PALLAS_EVENT_OMP_RELEASE_LOCK = 17, /**< Marks that a thread releases an OpenMP lock. */
    PALLAS_EVENT_OMP_TASK_CREATE = 18, /**< Marks that an OpenMP Task was/will be created in the current region. */
    PALLAS_EVENT_OMP_TASK_SWITCH = 19, /**< Indicates that the execution of the current task will be suspended and another task starts/restarts its execution.*/
    PALLAS_EVENT_OMP_TASK_COMPLETE = 20, /**< Indicates that the execution of an OpenMP task has finished. */
    PALLAS_EVENT_METRIC = 21, /**< A metric, stored at the location that recorded it. */
    PALLAS_EVENT_PARAMETER_STRING = 22, /**< Marks that in the current region, the specified string parameter has the specified value. */
    PALLAS_EVENT_PARAMETER_INT = 23, /**< Marks that in the current region, the specified integer parameter has the specified value. */
    PALLAS_EVENT_PARAMETER_UNSIGNED_INT = 24, /**< Marks that in the current region, the specified unsigned integer parameter has the specified value. */
    PALLAS_EVENT_THREAD_FORK = 25, /**< Marks that a thread forks a thread team. */
    PALLAS_EVENT_THREAD_JOIN = 26, /**< Marks that a team of threads is joint and only the master thread continues execution. */
    PALLAS_EVENT_THREAD_TEAM_BEGIN = 27, /**< The current location enters the specified thread team. */
    PALLAS_EVENT_THREAD_TEAM_END = 28, /**< The current location leaves the specified thread team. */
    PALLAS_EVENT_THREAD_ACQUIRE_LOCK = 29, /**< Marks that a thread acquires a lock. */
    PALLAS_EVENT_THREAD_RELEASE_LOCK = 30, /**< Marks that a thread releases a lock. */
    PALLAS_EVENT_THREAD_TASK_CREATE = 31, /**< Marks that a task in was/will be created and will be processed by the specified thread team. */
    PALLAS_EVENT_THREAD_TASK_SWITCH = 32,
    /**< Indicates that the execution of the current task will be suspended and another task starts/restarts its execution. Please note that this may change the current call stack of the executing location. */
    PALLAS_EVENT_THREAD_TASK_COMPLETE = 33, /**< Indicates that the execution of an OpenMP task has finished. */
    PALLAS_EVENT_THREAD_CREATE = 34, /**< The location created successfully a new thread. */
    PALLAS_EVENT_THREAD_BEGIN = 35, /**< Marks the beginning of a thread created by another thread. */
    PALLAS_EVENT_THREAD_WAIT = 36, /**< The location waits for the completion of another thread. */
    PALLAS_EVENT_THREAD_END = 37, /**< Marks the end of a thread. */
    PALLAS_EVENT_IO_CREATE_HANDLE = 38, /**< Marks the creation of a new active I/O handle that can be used by subsequent I/O operation events.*/
    PALLAS_EVENT_IO_DESTROY_HANDLE = 39, /**< Marks the end of an active I/O handle's lifetime.*/
    PALLAS_EVENT_IO_SEEK = 41, /**< Marks a change of the position, e.g., within a file.*/
    PALLAS_EVENT_IO_CHANGE_STATUS_FLAGS = 42, /**< Marks a change to the status flags associated with an active I/O handle.*/
    PALLAS_EVENT_IO_DELETE_FILE = 43, /**< Marks the deletion of an I/O file.*/
    PALLAS_EVENT_IO_OPERATION_BEGIN = 44, /**< Marks the beginning of a file operation (read, write, etc.).*/
    PALLAS_EVENT_IO_DUPLICATE_HANDLE = 40, /**< Marks the duplication of an already existing active I/O handle.*/
    PALLAS_EVENT_IO_OPERATION_TEST = 45, /**< Marks an unsuccessful test whether an I/O operation has already finished.*/
    PALLAS_EVENT_IO_OPERATION_ISSUED = 46, /**< Marks the successful initiation of a non-blocking operation (read, write, etc.) on an active I/O handle.*/
    PALLAS_EVENT_IO_OPERATION_COMPLETE = 47, /**< Marks the end of a file operation (read, write, etc.) on an active I/O handle.*/
    PALLAS_EVENT_IO_OPERATION_CANCELLED = 48, /**< Marks the successful cancellation of a non-blocking operation (read, write, etc.) on an active I/O handle.*/
    PALLAS_EVENT_IO_ACQUIRE_LOCK = 49, /**< Marks the acquisition of an I/O lock.*/
    PALLAS_EVENT_IO_RELEASE_LOCK = 50, /**< Marks the release of an I/O lock.*/
    PALLAS_EVENT_IO_TRY_LOCK = 51, /**< Marks when an I/O lock was requested but not granted.*/
    PALLAS_EVENT_PROGRAM_BEGIN = 52, /**< Marks the beginning of the program.*/
    PALLAS_EVENT_PROGRAM_END = 53, /**< Marks the end of the program.*/
    PALLAS_EVENT_NON_BLOCKING_COLLECTIVE_REQUEST = 54, /**< Indicates that a non-blocking collective operation was initiated.*/
    PALLAS_EVENT_NON_BLOCKING_COLLECTIVE_COMPLETE = 55, /**< Indicates that a non-blocking collective operation completed.*/
    PALLAS_EVENT_COMM_CREATE = 56, /**< Denotes the creation of a communicator.*/
    PALLAS_EVENT_COMM_DESTROY = 57, /**< Marks the communicator for destruction at the end of the enclosing MpiCollectiveBegin and MpiCollectiveEnd event pair. */
    PALLAS_EVENT_GENERIC = 58, /**< Event record identifier for any other event. */
    PALLAS_EVENT_BUFFER_FLUSH = 59, /**< Signals that the internal buffer was flushed at the given time. */

    PALLAS_EVENT_MAX_ID /**< Max Event Record ID */
};

#ifdef __cplusplus

struct custom_hash_unique_object_representation {
    using is_avalanching = void;

    [[nodiscard]] auto operator()(Token const& f) const noexcept -> uint64_t;
};

/**
 * A Map for counting Tokens.
 *
 * For each token, the size_t member counts the number of time the token appeared in the trace so far.
 *
 *  This class also comes with addition and multiplication, so that we can easily use them.
 */
struct TokenCountMap : ankerl::unordered_dense::map<Token, size_t, custom_hash_unique_object_representation> {
    /** Adds each (key, value) pair of the other map to this one. */
    void operator+=(const TokenCountMap& other);
    /** Substracts each (key, value) pair of the other map to this one. */
    void operator-=(const TokenCountMap& other);
    /** Returns a new map with the same keys, but each value has been multiplied by the given value.
     * @param multiplier Constant multiplier for each value.
     * @returns New map with a copy of the keys and the values. Each value has been multiplied by `multiplier`.
     */
    TokenCountMap operator*(size_t multiplier) const;

    void operator*=(size_t multiplier);

    /** Return the value associated with t, or 0 if t was not found.
     *
     *  This is useful when searching for a token count: if the token has never been encountered, it
     *  won't be found by the map find() function, and we return 0 (instead of an errornous value such
     *  as -1).
     *  @param t Token whose mapped value is accessed.
     *  @returns Mapped value associated with `t`, or 0 if t was not found..
     */
    [[nodiscard]] size_t get_value(const Token& t) const;
    /** Count the number of Events in the tokenCountMap. */
    [[nodiscard]] size_t getEventCount() const;
};
#endif

/** Defines a TokenCountMap. In C, defines a char[] of size sizeof(TokenCountMap). */
#define DEFINE_TokenCountMap(name) C_CXX(byte, TokenCountMap) name C([MAP_SIZE])
/** Defines a C++ vector. In C, defines a char[] of size sizeof(std::vector). */
#define DEFINE_Vector(type, name) C_CXX(byte, std::vector<type>) name C_CXX([VECTOR_SIZE], { std::vector<type>() })

/** Type of that sequence. Block is a function, Loop is a repetition of tokens.*/
enum SequenceType {
    SEQUENCE_BLOCK,
    SEQUENCE_LOOP,
};

/**
 * Structure to store a sequence in PALLAS format.
 */
typedef struct Sequence {
    /** ID of that sequence. */
    Token id CXX({Token()});
    /** Type of that sequence ( as explained in https://pallas.gitlabpages.inria.fr/pallas/#/02-pallas?id=performance-data ). */
    enum SequenceType type CXX({SEQUENCE_BLOCK});
    /** Vector of the durations of each sequence. */
    LinkedDurationVector* durations CXX({nullptr});
    /** Vector of the exclusive durations or block durations of each sequence.
     * - If this is a Block Sequence, it's duration - sum(Block Sequence Duration) - sum(Loop Sequence Exclusive Duration)
     * - If this is a Loop Sequence, it's sum(Block Sequence Duration) + sum (Loop Sequence Exclusive Durations)
     *
     * You can learn more in https://pallas.gitlabpages.inria.fr/pallas/#/02-pallas?id=performance-data
     */
    LinkedDurationVector* exclusive_durations CXX({nullptr});
    /** Vector of the timestamps of each sequence. */
    LinkedVector* timestamps CXX({nullptr});
    /** Hash value according to the hash32 function.*/
    uint32_t hash CXX({0});
    /** Vector of Token to store the sequence of tokens */
    DEFINE_Vector(Token, tokens);
    /**
     * A TokenCountMap counting each token in this Sequence (recursively).
     * It might not be initialized, which is why ::getTokenCount (writing or reading) exists.*/
    DEFINE_TokenCountMap(tokenCount);
#ifdef __cplusplus

public:
    /** Getter for the size of that Sequence.
     * @returns Number of tokens in that Sequence. */
    [[nodiscard]] size_t size() const;

    /** Getter for #tokenCount during the writting process.
     * If need be, counts the number of Token in that Sequence to initialize it.
     * When counting these tokens, it does so backwards. offsetMap allows you to start the count with an offset.
     * @returns Reference to #tokenCount.*/
    [[nodiscard]] TokenCountMap& getTokenCountWriting(const struct Thread* thread);

    /** Getter for #tokenCount during the reading process.
     * If need be, counts the number of Token in that Sequence to initialize it.
     * When counting these tokens, it does so forward. offsetMap allows you to start the count with an offset.
     * @returns Reference to #tokenCount.*/
    [[nodiscard]] TokenCountMap& getTokenCountReading(const pallas::Thread* thread,
                                        bool isReversedOrder = false);

    /** Tries to guess the name of the sequence
     * @returns A string that describes the sequence.
     */
    [[nodiscard]] std::string guessName(const pallas::Thread* thread) const;

    ~Sequence();
    Sequence(Sequence&&) = default;
    Sequence& operator=(Sequence&& other);
    Sequence(ParameterHandler& parameter_handler);
    explicit Sequence() {};
#endif
} Sequence;


/**
 * Structure to store a Loop in PALLAS format.
 */
typedef struct Loop {
    /** Token of the Sequence being repeated. */
    Token repeated_token;
    /** Token identifying that Loop. */
    Token self_id;
    /** Number of iterations of that loop. */
    unsigned int nb_iterations;
    /** Number of occurrences of that loop. */
    uint64_t nb_occurrences;
#ifdef __cplusplus
    /** Tries to guess the name of the loop. */
    [[nodiscard]] std::string guessName(const pallas::Thread* thread) const;
#endif
} Loop;


#define PALLAS_EVENT_DATA_MAX_SIZE 256 - sizeof(uint8_t) - sizeof(enum PALLAS(Record))
/**
 * Storage of raw event data in Pallas.
 */
typedef struct EventData {
    /** Record, i.e. signature / type of the event */
    enum Record record;
    /** Size of this event, including record and event_size. */
    uint8_t event_size;
    /** Data related to this event ( parameter of functions, etc. ). Ends at this + this.event_size. */
    byte event_data[PALLAS_EVENT_DATA_MAX_SIZE];
} __attribute__((packed, aligned(256))) EventData;

/**
 * Structure to store an Event.
 * Contains the timestamps of each occurrence of that particular event, as well as its attributes.
 */
typedef struct Event {
    /** ID of the Event */
    TokenId id;
    /** The Event being summarized.*/
    EventData data;
    /** Timestamps for each occurrence of that Event.*/
    LinkedVector* timestamps;
    /** Number of times that Event has happened. */
    size_t nb_occurrences;
    /** Storage for Attribute.*/
    byte* attribute_buffer;
    /** Size of #attribute_buffer.*/
    size_t attribute_buffer_size;
    /** Position of #attribute_buffer (ie. number of bytes used in #attribute_buffer).*/
    size_t attribute_pos;
    /** Offset in #attribute_buffer of the last AttributeList that was looked up.
     * Only used as a hint to speed up the sequential lookup of attribute lists. Not stored. */
    size_t attribute_cursor;
#ifdef __cplusplus
  Event(TokenId, const EventData&);
  Event() = default;
  void cleanEvent();
  /** Returns the AttributeList attached to the given occurrence of that Event, or nullptr if there is none. */
  [[nodiscard]] struct AttributeList* getAttributeList(size_t occurrence_id) const;
#endif
} Event;


/** Reference for a Thread. */
typedef uint32_t ThreadId;
/** Invalid ThreadId. */
#define PALLAS_THREAD_ID_INVALID ((PALLAS(ThreadId))PALLAS_UNDEFINED_UINT32)
/** Reference for a LocationGroup. */
typedef uint32_t LocationGroupId;
/** Invalid LocationGroupId. */
#define PALLAS_LOCATION_GROUP_ID_INVALID ((PALLAS(LocationGroupId))PALLAS_UNDEFINED_UINT32)
/** Main LocationGroupId. */
#define PALLAS_MAIN_LOCATION_GROUP_ID ((PALLAS(LocationGroupId))PALLAS_LOCATION_GROUP_ID_INVALID - 1)

/** A reference for everything after that. */
typedef uint32_t Ref;

/** Default value for an undefined uint8. */
#define PALLAS_UNDEFINED_UINT8 ((uint8_t)(~((uint8_t)0u)))
/** Default value for an undefined int8. */
#define PALLAS_UNDEFINED_INT8 ((int8_t)(~(PALLAS_UNDEFINED_UINT8 >> 1)))
/** Default value for an undefined uint16. */
#define PALLAS_UNDEFINED_UINT16 ((uint16_t)(~((uint16_t)0u)))
/** Default value for an undefined int16. */
#define PALLAS_UNDEFINED_INT16 ((int16_t)(~(PALLAS_UNDEFINED_UINT16 >> 1)))
/** Default value for an undefined uint32. */
#define PALLAS_UNDEFINED_UINT32 ((uint32_t)(~((uint32_t)0u)))
/** Default value for an undefined int32. */
#define PALLAS_UNDEFINED_INT32 ((int32_t)(~(PALLAS_UNDEFINED_UINT32 >> 1)))
/** Default value for an undefined uint64. */
#define PALLAS_UNDEFINED_UINT64 ((uint64_t)(~((uint64_t)0u)))
/** Default value for an undefined int64. */
#define PALLAS_UNDEFINED_INT64 ((int64_t)(~(PALLAS_UNDEFINED_UINT64 >> 1)))
/** Default value for an undefined type. */
#define PALLAS_UNDEFINED_TYPE PALLAS_UNDEFINED_UINT8


/** Reference for a String */
typedef Ref StringRef;
/** Invalid StringRef */
#define PALLAS_STRING_REF_INVALID ((PALLAS(StringRef))PALLAS_UNDEFINED_UINT32)
/**
 * Define a String reference structure used by PALLAS format.
 *
 * It has an ID and an associated char* with its length
 */
typedef struct String {
    /** Id of that String.*/
    StringRef string_ref;
    /** Actual C String */
    char* str;
    /** Length of #str.*/
    int length;
#ifdef __cplusplus
    ~String();
    std::string to_str() const
    {
        return std::string(str);
    }
#endif
} String;

/** Reference for a pallas::Region */
typedef Ref RegionRef;

#define PALLAS_REGION_REF_INVALID ((PALLAS(RegionRef))PALLAS_UNDEFINED_UINT32)
/** Invalid RegionRef */
/**
 * Define a Region that has an ID and a description.
 */
typedef struct Region {
    /** ID of that Region. */
    RegionRef region_ref;
    /** Description of that Region. */
    StringRef string_ref;
    /* TODO: add other information (eg. file, line number, etc.)  */
} Region;

/** Reference for an pallas::Attribute. */
typedef Ref AttributeRef;

/** Wrapper for enum pallas::AttributeType. */
typedef uint8_t pallas_type_t;

/**
 * Define an Attribute of a function call.
 */
typedef struct Attribute {
    /** ID of that Attribute. */
    AttributeRef attribute_ref;
    /** Name of that Attribute. */
    StringRef name;
    /** Description of that Attribute. */
    StringRef description;
    /** Type of that Attribute. */
    pallas_type_t type;
} Attribute;

/**
 * List of possible types of a Group.
 */
enum GroupType {
    /** Group of unknown type.*/
    GROUP_TYPE_UNKNOWN        = 0,
    /** Group of locations.*/
    GROUP_TYPE_LOCATIONS      = 1,
    /** Group of regions.*/
    GROUP_TYPE_REGIONS        = 2,
    /** Group of metrics.*/
    GROUP_TYPE_METRIC         = 3,
    /** List of locations which participated in the paradigm specified by the group definition.*/
    GROUP_TYPE_COMM_LOCATIONS = 4,
    /** A sub-group of the corresponding group definition with type
     *  GROUP_TYPE_COMM_LOCATIONS and the same paradigm.
     *  The sub-group is formed by listing the indexes of the
     *  GROUP_TYPE_COMM_LOCATIONS group.
     */
    GROUP_TYPE_COMM_GROUP     = 5,
    /** Special group type to efficiently handle self-like communicators
     *  (i.e., MPI_COMM_SELF and friends). At most one definition of
     *  this type is allowed to exist per paradigm.
     */
    GROUP_TYPE_COMM_SELF      = 6
};

/** List of known paradigms. Parallel paradigms have their expected paradigm class and known paradigm properties attached. */
enum Paradigm {
    /** An unknown paradigm. */
    PARADIGM_UNKNOWN = 0,
    /** User instrumentation. */
    PARADIGM_USER = 1,
    /** Compiler instrumentation. */
    PARADIGM_COMPILER = 2,
    /** OpenMP. */
    PARADIGM_OPENMP = 3,
    /** MPI. */
    PARADIGM_MPI = 4,
    /** CUDA. */
    PARADIGM_CUDA = 5,
    /** The measurement software. */
    PARADIGM_MEASUREMENT_SYSTEM = 6,
    /** POSIX threads. */
    PARADIGM_PTHREAD = 7,
    /** HMPP. */
    PARADIGM_HMPP = 8,
    /** OmpSs. */
    PARADIGM_OMPSS = 9,
    /** Hardware. */
    PARADIGM_HARDWARE = 10,
    /** GASPI. */
    PARADIGM_GASPI = 11,
    /** Unified Parallel C (UPC). */
    PARADIGM_UPC = 12,
    /** SGI SHMEM, Cray SHMEM, OpenSHMEM. */
    PARADIGM_SHMEM = 13,
    /** Windows threads. */
    PARADIGM_WINTHREAD = 14,
    /** Qt threads. */
    PARADIGM_QTTHREAD = 15,
    /** ACE threads. */
    PARADIGM_ACETHREAD = 16,
    /** TBB threads. */
    PARADIGM_TBBTHREAD = 17,
    /** OpenACC directives. */
    PARADIGM_OPENACC = 18,
    /** OpenCL API functions and kernels. */
    PARADIGM_OPENCL = 19,
    /** Multicore Task API functions. */
    PARADIGM_MTAPI = 20,
    /** Functions recorded by sampling, not by any means of instrumentation. */
    PARADIGM_SAMPLING = 21,
    /** Entity does not belong to any specific paradigm. */
    PARADIGM_NONE = 22,
    /** HIP API functions and kernels. */
    PARADIGM_HIP = 23,
    /** Kokkos API functions and kernels.*/
    PARADIGM_KOKKOS = 24,
    /** OpenMP target functions and kernels. */
    PARADIGM_OPENMP_TARGET = 25
};

/** Reference for a pallas::Group */
typedef Ref GroupRef;
/** Invalid GroupRef */
#define PALLAS_GROUPREF_INVALID ((PALLAS(StringRef))PALLAS_UNDEFINED_UINT32)

/**
 * Define a Group reference structure used by PALLAS format.
 */
typedef struct Group {
    /** ID of that Group. */
    GroupRef group_ref;
    /** Name of that Group. */
    StringRef name;
    /** The type of this group. */
    enum GroupType group_type;
    /** The paradigm of this group. */
    enum Paradigm paradigm;
    /** Number of members. */
    uint32_t numberOfMembers;
    /** Array of member id. */
    uint64_t* members;
#ifdef __cplusplus
    ~Group();
#endif
} Group;

/** Reference for a pallas::Comm */
typedef Ref CommRef;
/** Invalid CommRef */
#define PALLAS_COMMREF_INVALID ((PALLAS(StringRef))PALLAS_UNDEFINED_UINT32)
/**
 * Define a Comm reference structure used by PALLAS format.
 *
 */
typedef struct Comm {
    /** ID of that MPI communication.*/
    CommRef comm_ref;
    /** Name of that MPI communication. */
    StringRef name;
    /** Group of that MPI communication. */
    GroupRef group;
    /** Parent of that MPI communication. Invalid if there are no parents. */
    CommRef parent;
} Comm;


/** Reference for a pallas::MetricMember. */
typedef Ref MetricMemberRef;
/** Invalid MetricMemberRef */
#define PALLAS_METRICMEMBERREF_INVALID ((PALLAS(MetricMemberRef))PALLAS_UNDEFINED_UINT32)

/** The values of METRIC events are not stored in the event itself (otherwise, each measurement would
 * create a new event), but in the attribute list of each occurrence: the i-th value is stored in an
 * attribute whose reference is PALLAS_METRIC_VALUE_ATTRIBUTE_REF(i), in a reserved range.
 *
 * The MetricMember of a value is given by its position in the Metric of the event, and is only
 * resolved when reading: OTF2 allows the definitions to be written after the events, and the
 * references of the MetricMembers are not restricted to a range (e.g. EZTrace splits the reference
 * space among the MPI ranks). */
#define PALLAS_METRIC_ATTRIBUTE_REF_BASE ((uint32_t)0xF0000000u)
/** Reference of the Attribute that stores the index-th value of a METRIC event. */
#define PALLAS_METRIC_VALUE_ATTRIBUTE_REF(index) \
  ((PALLAS(AttributeRef))(PALLAS_METRIC_ATTRIBUTE_REF_BASE | ((uint32_t)(index) & ~PALLAS_METRIC_ATTRIBUTE_REF_BASE)))
/** Returns true if the Attribute reference stores a value of a METRIC event. */
#define PALLAS_IS_METRIC_ATTRIBUTE_REF(attribute_ref) \
  ((((uint32_t)(attribute_ref)) & PALLAS_METRIC_ATTRIBUTE_REF_BASE) == PALLAS_METRIC_ATTRIBUTE_REF_BASE)

typedef enum MetricType {
  PALLAS_METRIC_TYPE_OTHER, // Any metric of a type not explicitly listed below. 
  PALLAS_METRIC_TYPE_PAPI, // PAPI counter. 
  PALLAS_METRIC_TYPE_RUSAGE, // Resource usage counter. 
  PALLAS_METRIC_TYPE_USER  // User metrics. 
} MetricType;

typedef enum MetricMode { 
  PALLAS_METRIC_ACCUMULATED_START, // Accumulated metric, 'START' timing.
  PALLAS_METRIC_ACCUMULATED_POINT, // Accumulated metric, 'POINT' timing.
  PALLAS_METRIC_ACCUMULATED_LAST, // Accumulated metric, 'LAST' timing.
  PALLAS_METRIC_ACCUMULATED_NEXT, // Accumulated metric, 'NEXT' timing.
  PALLAS_METRIC_ABSOLUTE_POINT, // Absolute metric, 'POINT' timing.
  PALLAS_METRIC_ABSOLUTE_LAST, // Absolute metric, 'LAST' timing.
  PALLAS_METRIC_ABSOLUTE_NEXT, // Absolute metric, 'NEXT' timing.
  PALLAS_METRIC_RELATIVE_POINT, // Relative metric, 'POINT' timing.
  PALLAS_METRIC_RELATIVE_LAST, // Relative metric, 'LAST' timing.
  PALLAS_METRIC_RELATIVE_NEXT, // Relative metric, 'NEXT' timing.
} MetricMode;

typedef enum Base {
  PALLAS_BASE_BINARY, // Binary base.
  PALLAS_BASE_DECIMAL, // Decimal base.
} Base;

typedef enum Type {
  PALLAS_TYPE_NONE, // Undefined type.
  PALLAS_TYPE_UINT8, // Unsigned 8-bit integer.
  PALLAS_TYPE_UINT16, // Unsigned 16-bit integer.
  PALLAS_TYPE_UINT32, // Unsigned 32-bit integer.
  PALLAS_TYPE_UINT64, // Unsigned 64-bit integer.
  PALLAS_TYPE_INT8, // Signed 8-bit integer.
  PALLAS_TYPE_INT16, // Signed 16-bit integer.
  PALLAS_TYPE_INT32, // Signed 32-bit integer.
  PALLAS_TYPE_INT64, // Signed 64-bit integer.
  PALLAS_TYPE_FLOAT, // 32-bit floating point value
  PALLAS_TYPE_DOUBLE, // 64-bit floating point value
  PALLAS_TYPE_STRING, // Mapping of String identifiers.
  PALLAS_TYPE_ATTRIBUTE, // Mapping of Attribute identifiers.
  PALLAS_TYPE_LOCATION, // Mapping of Location identifiers.
  PALLAS_TYPE_REGION, // Mapping of Region identifiers.
  PALLAS_TYPE_GROUP, // Mapping of Group identifiers.
  PALLAS_TYPE_METRIC, // Mapping of Metric identifiers.
  PALLAS_TYPE_COMM, // Mapping of Comm identifiers.
  PALLAS_TYPE_PARAMETER, // Mapping of Parameter identifiers.
  PALLAS_TYPE_RMA_WIN, // Mapping of RmaWin identifiers.
  PALLAS_TYPE_SOURCE_CODE_LOCATION, // Mapping of SourceCodeLocation identifiers.
  PALLAS_TYPE_CALLING_CONTEXT, // Mapping of CallingContext identifiers.
  PALLAS_TYPE_INTERRUPT_GENERATOR, // Mapping of InterruptGenerator identifiers.
  PALLAS_TYPE_IO_FILE, // Mapping of IoFile identifiers.
  PALLAS_TYPE_IO_HANDLE, // Mapping of IoHandle identifiers.
  PALLAS_TYPE_LOCATION_GROUP  //Mapping of LocationGroup identifiers.
} Type;

  /** Reference for a pallas::Metric. */
typedef Ref MetricRef;
  /** Invalid MetricRef */
#define PALLAS_METRICREF_INVALID ((PALLAS(MetricRef))PALLAS_UNDEFINED_UINT32)

  typedef struct MetricValue {
    Type type;
    union Value {
      uint8_t  uint8;
      uint16_t uint16;
      uint32_t uint32;
      uint64_t uint64;
      int8_t   int8;
      int16_t  int16;
      int32_t  int32;
      int64_t  int64;
      float    float32;
      double   float64;
      StringRef string;
      AttributeRef attribute;
      Ref location;
      RegionRef region;
      GroupRef group;
      MetricRef metric;
      CommRef comm;
      Ref parameter;
      Ref rma;
      Ref source_code_location;
      Ref calling_context;
      Ref interrupt_generator;
      Ref io_file;
      Ref io_handle;
      LocationGroupId location_group;
    } value;

#ifdef __cplusplus
    std::string to_string() const {
      switch(type) {
      case PALLAS_TYPE_NONE:    return "";
      case PALLAS_TYPE_UINT8:   return std::to_string(value.uint8);
      case PALLAS_TYPE_UINT16:  return std::to_string(value.uint16);
      case PALLAS_TYPE_UINT32:  return std::to_string(value.uint32);
      case PALLAS_TYPE_UINT64:  return std::to_string(value.uint64);
      case PALLAS_TYPE_INT8:    return std::to_string(value.int8);
      case PALLAS_TYPE_INT16:   return std::to_string(value.int16);
      case PALLAS_TYPE_INT32:   return std::to_string(value.int32);
      case PALLAS_TYPE_INT64:   return std::to_string(value.int64);
      case PALLAS_TYPE_FLOAT:   return std::to_string(value.float32);
      case PALLAS_TYPE_DOUBLE:  return std::to_string(value.float64);

      case PALLAS_TYPE_STRING:   return std::to_string(value.string);
      case PALLAS_TYPE_ATTRIBUTE:return std::to_string(value.attribute);
      case PALLAS_TYPE_LOCATION: return std::to_string(value.location);
      case PALLAS_TYPE_REGION:   return std::to_string(value.region);
      case PALLAS_TYPE_GROUP:    return std::to_string(value.group);
      case PALLAS_TYPE_METRIC:   return std::to_string(value.metric);
      case PALLAS_TYPE_COMM:     return std::to_string(value.comm);
      case PALLAS_TYPE_PARAMETER:return std::to_string(value.parameter);
      case PALLAS_TYPE_RMA_WIN:  return std::to_string(value.rma);
      case PALLAS_TYPE_SOURCE_CODE_LOCATION:return std::to_string(value.source_code_location);
      case PALLAS_TYPE_CALLING_CONTEXT:     return std::to_string(value.calling_context);
      case PALLAS_TYPE_INTERRUPT_GENERATOR: return std::to_string(value.interrupt_generator);
      case PALLAS_TYPE_IO_FILE:             return std::to_string(value.io_file);
      case PALLAS_TYPE_IO_HANDLE:           return std::to_string(value.io_handle);
      case PALLAS_TYPE_LOCATION_GROUP:      return std::to_string(value.location_group);

      default: return "";
      }
    }
#endif
  } MetricValue;

/**
 * Define a MetricMember reference structure used by PALLAS format.
 *
 */
typedef struct MetricMember {
  /** ID of that Metric Member.*/
  MetricMemberRef metric_member_ref;
  /** Name of that Metric Member. */
  StringRef name;
  /** Description of that Metric Member. */
  StringRef description;
  /** Metric type: PAPI, etc. */
  MetricType metric_type;
  /** Metric mode: accumulative, fix, relative, etc.  */
  MetricMode metric_mode;
  /** Type of the value. eg. PALLAS_TYPE_INT64, PALLAS_TYPE_UINT64, etc. */
  pallas_type_t value_type;
  /** The recorded values should be handled in this given base, either binary or decimal. */
  Base base;
  /** The values inside the Metric events should be scaled by the factor base^exponent */
  int64_t exponent;
  /** Unit of the metric (eg. Bytes, Joules, etc. */
  StringRef unit_ref;
} MetricMember;

typedef enum MetricOccurrence {
  PALLAS_METRIC_SYNCHRONOUS_STRICT, // Metric occurs at every region enter and leave.
  PALLAS_METRIC_SYNCHRONOUS, // Metric occurs only at a region enter and leave, but does not need to occur at every enter/leave.
  PALLAS_METRIC_ASYNCHRONOUS, // Metric can occur at any place i.e. it is not related to region enter and leaves. 
} MetricOccurrence;

typedef enum RecorderKind {
  PALLAS_RECORDER_KIND_UNKNOWN, // No specific kind of recorder.
  PALLAS_RECORDER_KIND_ABSTRACT, // The metric class will only be recorded via a MetricInstance definitions.
  PALLAS_RECORDER_KIND_CPU, // This metric class will only be recorded by locations of type OTF2_LOCATION_TYPE_CPU_THREAD.
  PALLAS_RECORDER_KIND_GPU, // This metric class will only be recorded by locations of type OTF2_LOCATION_TYPE_GPU.
} RecorderKind;

typedef struct Metric {
  /** ID of that Metric */
  MetricRef metric_ref;
  /** Number of metrics within the set. */
  uint8_t numberOfMetrics;
  /** 	List of metric members. */
  MetricMemberRef* metric_members;
  /** Defines occurrence of a metric set. */
  MetricOccurrence metric_occurrence;
  /** What kind of locations will record this metric class. */
  RecorderKind recorderKind;
} Metric;
  
/**
 * A thread contains streams of events.
 *
 * It can be a regular thread (e.g. a pthread), or a GPU stream.
 */
typedef struct Thread {
    /** pallas::Archive containing this Thread. */
    struct Archive* archive;
    /** Id of this Thread. */
    ThreadId id;
    /** Array of events recorded in this Thread. */
    Event* events;
    /** Number of blocks of size pallas:Event allocated in #events. */
    size_t nb_allocated_events;
    /** Number of pallas::Event in #events. */
    size_t nb_events;
    /** Logical to physical indirection map for Events */
    DEFINE_Vector(uint32_t, event_id_map);

    /** Array of pallas::Sequence recorded in this Thread. */
    Sequence* sequences;
    /** Number of blocks of size pallas:Sequence allocated in #sequences. */
    size_t nb_allocated_sequences;
    /** Number of pallas::Sequence  in #sequences. */
    size_t nb_sequences;
    /** Logical to physical indirection map for Sequences */
    DEFINE_Vector(uint32_t, sequence_id_map);

    /** Id/Index of the entry point sequence of this Thread. */
    TokenId sequence_root;

    /** First timestamp of this thread. */
    pallas_timestamp_t first_timestamp;
    /** Map to associate the hash of the pallas::Sequence to their id.*/
#ifdef __cplusplus
    std::unordered_map<uint32_t, std::vector<TokenId> > hashToSequence;
#else
    byte hashToSequence[UNO_MAP_SIZE];
#endif
    /** Map to associate the hash of the pallas::EventSummaries to their id.*/
#ifdef __cplusplus
    std::unordered_map<uint32_t, std::vector<TokenId> > hashToEvent;
#else
    byte hashToEvent[UNO_MAP_SIZE];
#endif
    /** Array of pallas::Loop recorded in this Thread. */
    Loop* loops;
    /** Number of blocks of size pallas:Loop allocated in #loops. */
    size_t nb_allocated_loops;
    /** Number of pallas::Loop in #loops. */
    size_t nb_loops;
    /** Logical to physical indirection map for Loops */
    DEFINE_Vector(uint32_t, loop_id_map);
#ifdef __cplusplus
    /** Loads all the timestamps for all the Events and Sequences. */
    void loadTimestamps();
    /** Resets the offsets of all the timestamp / duration vectors.*/
    void resetVectorsOffsets();

    /** Returns the Event corresponding to the given Token. */
    [[nodiscard]] Event* getEvent(Token) const;

    /** Returns the first Token matching a Sequence for the given array, Token() if nothing matches.
     * @param array Array of tokens.
     * @param array_size Number of tokens in array.
     * @param hash Hash32 of the array. Optional.
     */
    [[nodiscard]] Token matchSequenceIdFromArray(Token* array, size_t array_size, uint32_t hash = 0) const;
    [[nodiscard]] Loop* getLoop(Token) const;

    /** Returns the n-th token in the given Sequence/Loop. */
    [[nodiscard]] Token& getToken(Token, int) const;

    /** Returns the corresponding Sequence. Cannot return an invalid Sequence. */
    [[nodiscard]] Sequence* getSequence(Token) const;

    /** Return the duration of the thread. */
    [[nodiscard]] pallas_duration_t getDuration() const;

    /** Return the first timestamp of the thread. */
    [[nodiscard]] pallas_timestamp_t getFirstTimestamp() const;

    /** Return the last timestamp of the thread. */
    [[nodiscard]] pallas_timestamp_t getLastTimestamp() const;

    /** Return the number of events of the thread. */
    [[nodiscard]] size_t getEventCount() const;

    /**
     * Get the given Token, along with its id.
     * E_E, E_L, E_S indicates an Enter, Leave or Singleton Event.
     * S and L indicates a Sequence or a Loop.
     */
    [[nodiscard]] std::string getTokenString(Token) const;
    /** Returns a string for that array of Tokens */
    [[nodiscard]] std::string getTokenArrayString(const Token* array, size_t start_index, size_t len) const;

    /** Returns a string describing that Event. */
    [[nodiscard]] std::string getEventString(EventData *e) const;

    [[nodiscard]] std::map<Token, pallas_duration_t> getSnapshotViewExact(pallas_timestamp_t start, pallas_timestamp_t end) const;

    /** Prints a vector of Token. */

    void printTokenVector(const std::vector<Token> &) const;

    /** Prints the Sequence corresponding to the given Token. */

    void printSequence(Token) const;

    /** Prints an Attribute. */

    void printAttribute(AttributeRef) const;

    /** Prints a String (checks for validity first). */
    void printString(StringRef) const;
    std::string stringRefToString(StringRef) const;

    /** Prints an AttributeRef (checks for validity first). */
    void printAttributeRef(AttributeRef) const;
    std::string attributeRefToString(AttributeRef) const;

    /** Prints an CommRef (checks for validity first). */
    void printCommRef(CommRef) const;
    std::string commRefToString(CommRef) const;

    /** Prints an GroupRef (checks for validity first). */
    void printGroupRef(GroupRef) const;
    std::string groupRefToString(GroupRef) const;

    /** Prints a Ref for a Location (checks for validity first). */
    void printLocation(Ref) const;
    std::string locationRefToString(Ref) const;

    /** Prints an RegionRef (checks for validity first). */
    void printRegion(RegionRef) const;
    std::string regionRefToString(RegionRef) const;

    /** Prints an MetricRef (checks for validity first). */
    void printMetricRef(MetricRef) const;
    std::string metricRefToString(MetricRef) const;

    /** Prints an MetricMemberRef (checks for validity first). */
    void printMetricMemberRef(MetricMemberRef) const;
    std::string metricMemberRefToString(MetricMemberRef) const;

    /** If event is Enter or Leave, returns the name of the region. Otherwise, returns "INVALID". */
    [[nodiscard]] const char* getRegionStringFromEvent(EventData *e) const;

    /** Prints the value of the attribute.*/
    void printAttributeValue(const struct AttributeData *attr, pallas_type_t type) const;
    std::string attributeValueToString(const struct AttributeData* attr, pallas_type_t type) const;

    /** Converts an AttributeList to a vector. */
    std::vector<AttributeData> getAttributes(const struct AttributeList* attribute_list) const;

    /** Prints an Attribute and its value.*/
    void printAttribute(const struct AttributeData *attr) const;
    std::string attributeToString(const struct AttributeData* attr) const;

    /** Prints a list of Attribute. */
    void printAttributeList(const struct AttributeList *attribute_list) const;
    
    /** Prints the attributes of an EventOccurrence. */
    void printEventAttribute(const struct EventOccurrence *es) const;
    /** Returns the attributes of an occurrence of a METRIC event, the values being named after
     *  the MetricMembers of the metric (e.g. " { energy: 1.5, counter: 12 }"). */
    std::string metricOccurrenceToString(const struct EventOccurrence *es) const;
    /** Returns the Attributes attached to an EventOccurrence. */
    std::vector<AttributeData> getAttributes(const struct EventOccurrence *es) const;

    /** Returns the name of the thread. */
    [[nodiscard]] const char *getName() const;
    /**
     * Stores this thread.
     * @param path Path to the root folder of the trace.
     * @param parameter_handler Handler for the storage parameters.
     * @param load_thread Indicates if you should load the timestamps before writing.
     */
    void store(const char *path, const ParameterHandler *parameter_handler, bool load_thread = false);

    /**
     * Returns a snapshot of the thread's total time spent in each Block Sequence during that time frame.
     */
  //    [[nodiscard]] std::map<Token, pallas_duration_t> getSnapshotView(pallas_timestamp_t start, pallas_timestamp_t end) const;
  [[nodiscard]] std::map<std::tuple<Token,std::string>, pallas_duration_t> getSnapshotView(pallas_timestamp_t start, pallas_timestamp_t end) const;

    /**
     * Returns a snapshot of the thread's total time spent in each Block Sequence during that time frame, grouped by name.
     */
    [[nodiscard]] std::map<std::string, pallas_duration_t> getSnapshotViewByName(pallas_timestamp_t start, pallas_timestamp_t end) const;

    // /*** Returns a snapshot of the thread's total time spent in each Block Sequence in *filter* during that time frame. */
    // std::map<Token, pallas_duration_t> getSnapshotViewFast(pallas_timestamp_t start, pallas_timestamp_t end,
    //                                                        std::vector<Token> &filter) const;

    /*** Returns a snapshot of the thread's total time spent in each Block Sequence during that time frame. */
  [[nodiscard]] std::map<std::tuple<Token,std::string>, pallas_duration_t> getSnapshotViewFast(pallas_timestamp_t start, pallas_timestamp_t end) const;

    /** Create a blank new Thread. This is used when reading the trace. */
    Thread();

    // Make sure this object is never copied
    Thread(const Thread &) = delete;

    void operator=(const Thread &) = delete;

    Thread(Thread&&) = default;

    Thread& operator=(Thread&&) = default;

    ~Thread();
#endif
} Thread;

#ifdef __cplusplus
}; /* namespace pallas */
extern "C" {
#endif
/** Allocates a new thread */
extern PALLAS(Thread)* pallas_thread_new(void);

/**
 * Return the thread name of the thread.
 */
extern const char* pallas_thread_get_name(PALLAS(Thread)* thread);

/**
 * Return the duration of the thread
 */
pallas_duration_t get_duration(PALLAS(Thread)* t);

/**
 * Return the first timestamp of the thread
 */
pallas_timestamp_t get_first_timestamp(PALLAS(Thread)* t);

/**
 * Return the last timestamp of the thread
 */
pallas_timestamp_t get_last_timestamp(PALLAS(Thread)* t);

/**
 * Return the number of events of the thread
 */
size_t get_event_count(PALLAS(Thread)* t);


/**
 * Print the content of sequence seq_id
 */
extern void pallas_print_sequence(PALLAS(Thread)* thread, PALLAS(Token) seq_id);

/**
 * Print the subset of a repeated_token array
 */
extern void pallas_print_token_array(PALLAS(Thread)* thread,
                                     PALLAS(Token)* token_array,
                                     int index_start,
                                     int index_stop);

/**
 * Print a repeated_token
 */
extern void pallas_print_token(PALLAS(Thread)* thread, PALLAS(Token) token);


/**
 * Return the loop whose id is loop_id
 *  - return NULL if loop_id is unknown
 */
extern struct PALLAS(Loop)* pallas_get_loop(PALLAS(Thread)* thread_trace, PALLAS(Token) loop_id);

/**
 * Return the sequence whose id is sequence_id
 * @returns NULL if sequence_id is unknown
 */
extern struct PALLAS(Sequence)* pallas_get_sequence(PALLAS(Thread)* thread_trace, PALLAS(Token) seq_id);

/**
 * Return the event whose id is event_id
 *  - return NULL if event_id is unknown
 */
extern struct PALLAS(Event)* pallas_get_event(PALLAS(Thread)* thread_trace, PALLAS(Token) evt_id);

/**
 * Get the nth token of a given Sequence.
 */
extern PALLAS(Token) pallas_get_token(PALLAS(Thread)* trace, PALLAS(Token) sequence, int index);

// Says here that we shouldn't send a pallas::Token, but that's because it doesn't know
// We made the pallas_token type that matches it. This works as long as the C++ and C version
// of the struct both have the same elements. Don't care about the rest.

/** Returns the size of the given sequence. */
extern size_t pallas_sequence_get_size(PALLAS(Sequence)* sequence);

/** Returns the nth token of the given sequence. */
extern PALLAS(Token) pallas_sequence_get_token(PALLAS(Sequence)* sequence, int index);

/** Does a safe-ish realloc the the given buffer.
 * Given the use of realloc, it does not call the constructor  of the newly created objects.
 *
 * Given a buffer, its current size, a new desired size and its containing object's datatype,
 * changes the size of the buffer using realloc, or if it fails, malloc and memmove, then frees the old buffer.
 * This is better than a realloc because it moves the data around, but it is also slower.
 * Checks for error at malloc.
 */
extern void* pallas_realloc(void* buffer, int cur_size, int new_size, size_t datatype_size);

#ifdef __cplusplus
};
#endif
#ifdef __cplusplus
/**
 * Doubles the memory allocated for the given buffer and calls the constructor for the given objects.
 */
template <typename T>
void doubleMemorySpaceConstructor(T*& originalArray, size_t& counter) {
    // new T[]() value-initializes all the elements: members without a default
    // initializer are zeroed (eg. Event::timestamps, deleted by
    // Thread::~Thread for every allocated event).  The first `counter` ones
    // are about to be replaced by the existing objects: destroy them first,
    // otherwise what their constructor allocated is leaked.  The other ones
    // are already constructed and must not be constructed a second time.
    T* newArray = new T[counter * 2]();
    for (size_t i = 0; i < counter; ++i) {
        newArray[i].~T();
    }
    // Move the existing objects bitwise, without destructing them.
    std::memcpy(static_cast<void*>(newArray), originalArray, counter * sizeof(T));
    // The old slots are now empty shells that delete[] can destroy safely.
    std::memset(static_cast<void*>(originalArray), 0, counter * sizeof(T));

    // Delete then replace the original array
    delete[]originalArray;
    originalArray = newArray;
    counter *= 2;
}
#endif

/**
 * Primitive for DOFOR loops
 */
#define DOFOR(var_name, max) for (int var_name = 0; var_name < max; var_name++)

/* -*-
   mode: c++;
   c-file-style: "k&r";
   c-basic-offset 2;
   tab-width 2 ;
   indent-tabs-mode nil
   -*- */
