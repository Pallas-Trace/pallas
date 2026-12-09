/*
 * Copyright (C) Telecom SudParis
 * See LICENSE in top-level directory.
 */

/* Check that METRIC events are recorded as a single event per metric
 * (the measured values being stored as attributes of each occurrence),
 * and that the values can be read back and displayed with the name of
 * their MetricMember, including when the definitions are written after the
 * events (allowed by OTF2) and when the MetricMember references are large
 * (EZTrace splits the reference space among the MPI ranks). */

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "pallas/pallas.h"
#include "pallas/pallas_archive.h"
#include "pallas/pallas_attribute.h"
#include "pallas/pallas_read.h"
#include "pallas/pallas_record.h"
#include "pallas/utils/pallas_storage.h"
#include "pallas/pallas_write.h"

using namespace pallas;

#define NB_SAMPLES 1000
#define TRACE_DIR "test_metrics_trace"
#define TRACE_DIR_LATE "test_metrics_trace_late_definitions"

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            exit(EXIT_FAILURE);                                                  \
        }                                                                        \
    } while (0)

enum : StringRef { STR_PROCESS, STR_THREAD, STR_FUNCTION, STR_ENERGY, STR_COUNTER, STR_TAG, STR_EMPTY };
static const AttributeRef TAG_ATTRIBUTE = 0;
/* Scenario 1: small references, definitions before the events.
 * Scenario 2: references that only differ by their high bits, definitions after the events. */
static MetricMemberRef ENERGY_MEMBER = 0;
static MetricMemberRef COUNTER_MEMBER = 1;
static const MetricRef METRIC = 0;

static double energy(int i) { return 0.107758 + 2.45 * i; }
static uint64_t counter(int i) { return 1000 + 17 * i; }

static void define_metric(GlobalArchive& globalArchive) {
    globalArchive.addMetricMember(ENERGY_MEMBER, STR_ENERGY, STR_EMPTY, PALLAS_METRIC_TYPE_OTHER, PALLAS_METRIC_ABSOLUTE_POINT,
                                  PALLAS_TYPE_DOUBLE, PALLAS_BASE_DECIMAL, 0, STR_EMPTY);
    globalArchive.addMetricMember(COUNTER_MEMBER, STR_COUNTER, STR_EMPTY, PALLAS_METRIC_TYPE_OTHER,
                                  PALLAS_METRIC_ACCUMULATED_START, PALLAS_TYPE_UINT64, PALLAS_BASE_DECIMAL, 0, STR_EMPTY);
    MetricMemberRef members[] = {ENERGY_MEMBER, COUNTER_MEMBER};
    globalArchive.addMetric(METRIC, 2, members, PALLAS_METRIC_ASYNCHRONOUS, PALLAS_RECORDER_KIND_CPU);
}

static void write_trace(const char* dir, bool late_definitions) {
    GlobalArchive globalArchive(dir, "main");
    globalArchive.addString(STR_PROCESS, "Main process");
    globalArchive.addString(STR_THREAD, "main_thread");
    globalArchive.addString(STR_FUNCTION, "function");
    globalArchive.addString(STR_ENERGY, "ENERGY");
    globalArchive.addString(STR_COUNTER, "COUNTER");
    globalArchive.addString(STR_TAG, "tag");
    globalArchive.addString(STR_EMPTY, "");
    globalArchive.addRegion(0, STR_FUNCTION);
    globalArchive.addAttribute(TAG_ATTRIBUTE, STR_TAG, STR_EMPTY, PALLAS_TYPE_UINT32);
    if (!late_definitions)
        define_metric(globalArchive);
    globalArchive.defineLocationGroup(0, STR_PROCESS, 0);

    Archive mainProcess(globalArchive, 0);
    mainProcess.global_archive = &globalArchive;
    mainProcess.defineLocation(0, STR_THREAD, 0);

    ThreadWriter writer(mainProcess, 0);
    pallas_timestamp_t ts = 1;
    for (int i = 0; i < NB_SAMPLES; i++) {
        pallas_record_enter(&writer, nullptr, ts++, 0);

        MetricValue values[2];
        values[0].type = PALLAS_TYPE_DOUBLE;
        values[0].value.float64 = energy(i);
        values[1].type = PALLAS_TYPE_UINT64;
        values[1].value.uint64 = counter(i);

        if (i % 2 == 0) {
            /* user-provided attributes must be kept */
            AttributeList attributes;
            pallas_attribute_list_init(&attributes);
            AttributeValue tag;
            tag.uint32 = i;
            pallas_attribute_list_add_attribute(&attributes, TAG_ATTRIBUTE, sizeof(tag.uint32), tag);
            pallas_record_metric(&writer, &attributes, ts++, METRIC, 2, values);
        } else {
            pallas_record_metric(&writer, nullptr, ts++, METRIC, 2, values);
        }

        pallas_record_leave(&writer, nullptr, ts++, 0);
    }
    writer.threadClose();
    if (late_definitions)
        define_metric(globalArchive);
    mainProcess.store();
    globalArchive.store();
}

static void check_occurrence(Thread* thread, Event* event, size_t occ) {
    MetricRef metric;
    uint8_t nb_values = 0;
    MetricValue* values = nullptr;
    AttributeList* attributes = event->getAttributeList(occ);
    CHECK(attributes != nullptr);
    pallas_read_metric_occurrence(&event->data, attributes, &metric, &nb_values, &values);
    CHECK(metric == METRIC);
    CHECK(nb_values == 2);
    CHECK(values[0].type == PALLAS_TYPE_DOUBLE);
    CHECK(values[0].value.float64 == energy(occ));
    CHECK(values[1].type == PALLAS_TYPE_UINT64);
    CHECK(values[1].value.uint64 == counter(occ));
    delete[] values;

    /* the user attribute is still there, and the values are in the reserved attributes */
    bool found_tag = false, found_energy = false, found_counter = false;
    for (auto& attr : thread->getAttributes(attributes)) {
        if (attr.ref == TAG_ATTRIBUTE) {
            CHECK(attr.value.uint32 == occ);
            found_tag = true;
        } else if (attr.ref == PALLAS_METRIC_VALUE_ATTRIBUTE_REF(0)) {
            CHECK(attr.value.float64 == energy(occ));
            found_energy = true;
        } else if (attr.ref == PALLAS_METRIC_VALUE_ATTRIBUTE_REF(1)) {
            CHECK(attr.value.uint64 == counter(occ));
            found_counter = true;
        }
    }
    CHECK(found_tag == (occ % 2 == 0));
    CHECK(found_energy);
    CHECK(found_counter);

    /* the values are displayed with the name of their MetricMember */
    EventOccurrence e;
    e.event = &event->data;
    e.timestamp = 0;
    e.attributes = attributes;
    std::string s = thread->metricOccurrenceToString(&e);
    char expected[256];
    snprintf(expected, sizeof(expected), "ENERGY: %f, COUNTER: %" PRIu64, energy(occ), counter(occ));
    if (s.find(expected) == std::string::npos) {
        fprintf(stderr, "occurrence %zu: \"%s\" does not contain \"%s\"\n", occ, s.c_str(), expected);
        CHECK(false);
    }
    CHECK((s.find("tag") != std::string::npos) == (occ % 2 == 0));
}

static void read_trace(const char* dir) {
    std::string path = std::string(dir) + "/main.pallas";
    auto* trace = pallas_open_trace(path.c_str());
    CHECK(trace != nullptr);
    auto threads = trace->getThreadList();
    CHECK(threads.size() == 1);
    Thread* thread = threads[0];

    Event* metric_event = nullptr;
    for (size_t i = 0; i < thread->nb_events; i++) {
        if (thread->events[i].data.record == PALLAS_EVENT_METRIC) {
            CHECK(metric_event == nullptr); /* only one METRIC event */
            metric_event = &thread->events[i];
        }
    }
    CHECK(metric_event != nullptr);
    CHECK(metric_event->nb_occurrences == NB_SAMPLES);

    /* The event description does not contain any value */
    std::string event_string = thread->getEventString(&metric_event->data);
    printf("%s\n", event_string.c_str());
    CHECK(event_string.find("=") == std::string::npos);
    CHECK(event_string.find("ENERGY") != std::string::npos);

    /* sequential access */
    for (size_t occ = 0; occ < NB_SAMPLES; occ++)
        check_occurrence(thread, metric_event, occ);
    /* backward access */
    for (size_t occ = NB_SAMPLES; occ > 0; occ--)
        check_occurrence(thread, metric_event, occ - 1);
    /* out of range */
    CHECK(metric_event->getAttributeList(NB_SAMPLES) == nullptr);

    delete trace;
}

int main() {
    write_trace(TRACE_DIR, false);
    read_trace(TRACE_DIR);

    ENERGY_MEMBER = 0x10000001;
    COUNTER_MEMBER = 0x00000001;
    write_trace(TRACE_DIR_LATE, true);
    read_trace(TRACE_DIR_LATE);
    printf("Success\n");
    return EXIT_SUCCESS;
}
