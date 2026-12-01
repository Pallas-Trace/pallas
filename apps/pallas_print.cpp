/*
 * Copyright (C) Telecom SudParis
 * See LICENSE in top-level directory.
 */
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <iomanip>

#include "pallas/pallas.h"
#include "pallas/pallas_archive.h"
#include "pallas/pallas_read.h"

#include "pallas/utils/pallas_log.h"
#include "pallas/utils/pallas_storage.h"

bool verbose = false;
bool per_thread = false;
bool show_durations = false;
bool show_timestamps = true;
int thread_to_print = -1;
bool flamegraph = false;
bool csv = false;
bool csv_bulk = false;
int nb_intervals = 0;
bool show_structure = false;

/* Column layout of the human-readable output:
 *   [Token] [Timestamps] [Durations] [Thread] [Token (verbose)] Content
 * Each column is followed by COLUMN_SEPARATOR. */
static int TIMESTAMP_WIDTH = 21;
static int DURATION_WIDTH = 21;
static constexpr int STRUCTURE_WIDTH = 16;
static constexpr int VERBOSE_TOKEN_WIDTH = 10;
static constexpr const char* COLUMN_SEPARATOR = "  ";
static int thread_column_width = 10;

/* Durations are only known for sequences and loops, so they are only shown in structure mode. */
static bool _durations_shown() {
  return show_durations && show_structure;
}

static bool _thread_column_shown() {
  return !per_thread && !show_structure;
}

static void _print_timestamp(pallas_timestamp_t ts) {
  if (show_timestamps) {
    std::cout.precision(9);
    std::cout << std::right << std::setw(TIMESTAMP_WIDTH) << std::fixed << ts / 1e9 << COLUMN_SEPARATOR;
  }
}

static void _print_blank_timestamp() {
  if (show_timestamps) {
    std::cout << std::setw(TIMESTAMP_WIDTH) << "" << COLUMN_SEPARATOR;
  }
}

static void _print_duration(pallas_duration_t d) {
  if (_durations_shown()) {
    std::cout.precision(9);
    std::cout << std::right << std::setw(DURATION_WIDTH) << std::fixed << d / 1e9 << COLUMN_SEPARATOR;
  }
}

static void _print_blank_duration() {
  if (_durations_shown()) {
    std::cout << std::setw(DURATION_WIDTH) << "" << COLUMN_SEPARATOR;
  }
}

static void _print_thread(const char* name) {
  if (_thread_column_shown()) {
    std::cout << std::left << std::setw(thread_column_width) << name << std::right << COLUMN_SEPARATOR;
  }
}

/* Number of displayed characters in a UTF-8 string (the structure tree uses multi-byte box characters). */
static size_t _display_width(const std::string& s) {
  size_t width = 0;
  for (const unsigned char c : s) {
    if ((c & 0xC0) != 0x80)
      width++;
  }
  return width;
}

/* Print the structure cell, padded so that the following columns stay aligned. */
static void _print_structure_cell(const std::string& cell) {
  const size_t width = _display_width(cell);
  std::cout << cell;
  if (width < STRUCTURE_WIDTH)
    std::cout << std::string(STRUCTURE_WIDTH - width, ' ');
  std::cout << COLUMN_SEPARATOR;
}

static void _print_header() {
  if (show_structure)
    _print_structure_cell("Token");
  if (show_timestamps)
    std::cout << std::right << std::setw(TIMESTAMP_WIDTH) << "Timestamps" << COLUMN_SEPARATOR;
  if (_durations_shown())
    std::cout << std::right << std::setw(DURATION_WIDTH) << "Durations" << COLUMN_SEPARATOR;
  _print_thread("Thread");
  if (verbose && !show_structure)
    std::cout << std::left << std::setw(VERBOSE_TOKEN_WIDTH) << "Token" << std::right;
  std::cout << "Content" << std::endl;
}

/* Announce which thread is printed next (per-thread and structure modes). */
static void _print_thread_banner(const pallas::Thread* thread) {
  std::cout << "--- Thread " << thread->id << "(" << thread->getName() << ")" << " ---" << std::endl;
}

/* Size the timestamp and duration columns to fit the largest timestamp of the trace. */
static void _compute_time_column_widths(pallas::GlobalArchive& trace) {
  pallas_timestamp_t max_timestamp = 0;
  for (auto* thread : trace.getThreadList()) {
    max_timestamp = std::max(max_timestamp, thread->getLastTimestamp());
  }
  std::ostringstream formatted;
  formatted.precision(9);
  formatted << std::fixed << max_timestamp / 1e9;
  const int value_width = static_cast<int>(formatted.str().size());
  TIMESTAMP_WIDTH = std::max(static_cast<int>(strlen("Timestamps")), value_width);
  DURATION_WIDTH = std::max(static_cast<int>(strlen("Durations")), value_width);
}

/* Compute the width of the thread column from the names of the threads. */
static void _compute_thread_column_width(pallas::GlobalArchive& trace) {
  thread_column_width = static_cast<int>(strlen("Thread"));
  for (auto* thread : trace.getThreadList()) {
    thread_column_width = std::max(thread_column_width, static_cast<int>(strlen(thread->getName())));
  }
}

/* Print one event */
static void printEvent(const pallas::Thread* thread, const pallas::Token token, const pallas::EventOccurrence e) {
  _print_timestamp(e.timestamp);
  _print_blank_duration();
  _print_thread(thread->getName());
  if (verbose) {
    std::cout << std::left << std::setw(VERBOSE_TOKEN_WIDTH) << thread->getTokenString(token) << std::right;
  }
  std::cout << thread->getEventString(e.event);
  thread->printEventAttribute(&e);
  std::cout << std::endl;
}

bool isReadingOver(const std::vector<pallas::ThreadReader>& readers) {
  for (const auto& reader : readers) {
    if (!reader.isEndOfTrace()) {
      return false;
    }
  }
  return true;
}

struct thread_data {
  std::vector<std::string> callstack{};
  std::vector<pallas_duration_t> callstack_duration{};
  std::vector<pallas_timestamp_t> callstack_timestamp{};
  pallas_timestamp_t last_timestamp;
};

void printFlame(std::map<pallas::ThreadReader*, struct thread_data> &threads_data,
		pallas::ThreadReader* min_reader,
		pallas::EventOccurrence& e) {

  // This lambda prints the callstack in the flamegraph format
  auto  _print_callstack = [&]() {
    auto duration = 0;
    if(! threads_data[min_reader].callstack_duration.empty()) {
      duration = threads_data[min_reader].callstack_duration.back();
    }
    for(auto str: threads_data[min_reader].callstack) {
      std::cout<<";"<<str;
    }
    if(threads_data[min_reader].callstack.empty()) std::cout<<";";

    std::cout<<" "<<duration<<std::endl;
  };

  if(e.event->record == pallas::PALLAS_EVENT_ENTER) {
    // Start a new frame
    const char* function_name = min_reader->thread_trace->getRegionStringFromEvent(e.event);

    // Print the previous frame
    _print_callstack();

    // Start a new callstack duration
    threads_data[min_reader].callstack.emplace_back(std::string(function_name));
    // FIXME THIS SHOULD BE e.durations but it doesn't work yet
    threads_data[min_reader].callstack_duration.emplace_back(0);

  } else if(e.event->record == pallas::PALLAS_EVENT_LEAVE) {
    // End a frame
    const char* function_name = min_reader->thread_trace->getRegionStringFromEvent(e.event);
    // Print the current frame
    _print_callstack();

    // Start a new frame

    threads_data[min_reader].callstack.pop_back();
    threads_data[min_reader].callstack_duration.pop_back();
    if(threads_data[min_reader].callstack_duration.empty()) {
        threads_data[min_reader].callstack_duration.push_back(0);
    }
    // FIXME this should be e.duration
    threads_data[min_reader].callstack_duration.back() = 0; // reset the counter

  } else {
    // Accumulate duration in the current frame
    if(threads_data[min_reader].callstack_duration.empty()) threads_data[min_reader].callstack_duration.push_back(0);
    // FIXME this should be e.duration
    threads_data[min_reader].callstack_duration.back() += 0;
  }


}

void printCSV(std::map<pallas::ThreadReader*, struct thread_data> &threads_data,
	      pallas::ThreadReader* min_reader,
	      pallas::EventOccurrence& e) {

  // This lambda prints the callstack in the flamegraph format
  auto  _print_callstack = [&]() {
    pallas_duration_t duration = 0;
    if(! threads_data[min_reader].callstack_duration.empty()) {
      duration = threads_data[min_reader].callstack_duration.back();
    }

    pallas_timestamp_t first_timestamp = min_reader->thread_trace->getFirstTimestamp();
    if(! threads_data[min_reader].callstack_timestamp.empty()) {
      first_timestamp = threads_data[min_reader].callstack_timestamp.back();
    }


    static bool first_line = true;
    if(first_line) {
      std::cout<<"Thread,Function,Start,Finish,Duration\n";
      first_line = false;
    }

    std::cout<<min_reader->thread_trace->getName()<<",";
    if(threads_data[min_reader].callstack.empty())
      std::cout<<"main";
    else
      std::cout<<threads_data[min_reader].callstack.back();

    std::cout<<","<<first_timestamp<<","<<first_timestamp+duration<<","<<duration<<std::endl;

     // Check that timestamps to not overlap
    pallas_assert_always(threads_data[min_reader].last_timestamp <= first_timestamp);
    threads_data[min_reader].last_timestamp = first_timestamp + duration;
  };

  if(e.event->record == pallas::PALLAS_EVENT_ENTER) {
    // Start a new frame
    const char* function_name = min_reader->thread_trace->getRegionStringFromEvent(e.event);

    // Print the previous frame
    _print_callstack();

    // Start a new callstack duration
    threads_data[min_reader].callstack.emplace_back(std::string(function_name));
    // FIXME this should be e.duration
    threads_data[min_reader].callstack_duration.emplace_back(0);
    threads_data[min_reader].callstack_timestamp.emplace_back(e.timestamp);

  } else if(e.event->record == pallas::PALLAS_EVENT_LEAVE) {
    // End a frame
    const char* function_name = min_reader->thread_trace->getRegionStringFromEvent(e.event);
    // Print the current frame
    _print_callstack();

    // Start a new frame

    threads_data[min_reader].callstack.pop_back();
    threads_data[min_reader].callstack_duration.pop_back();
    if(threads_data[min_reader].callstack_duration.empty()) threads_data[min_reader].callstack_duration.push_back(0);
    // FIXME this should be e.duration
    threads_data[min_reader].callstack_duration.back() = 0; // reset the counter

    threads_data[min_reader].callstack_timestamp.pop_back();
    if(threads_data[min_reader].callstack_timestamp.empty()) threads_data[min_reader].callstack_timestamp.push_back(0);
    threads_data[min_reader].callstack_timestamp.back() = e.timestamp; // reset the counter

  } else {
    // Accumulate duration in the current frame
    if(threads_data[min_reader].callstack_duration.empty()) threads_data[min_reader].callstack_duration.push_back(0);
    // FIXME this should be e.duration
    threads_data[min_reader].callstack_duration.back() += 0;

  }
}

/** Print the trace as a CSV. Each line contains:
 *   - Thread: the thread that called a function
 *   - Function: the name of the function
 *   - Start: the timestamp of the begining of the function
 *   - Finish: the timestamp of the end of the function
 *   - Duration: the duration of the function
 *
 * Unlike with printCSV, the function calls timestamp may overlap: if
 * foo calls bar, this will look like this:
 * T0,foo,17,25,8
 * T0,bar,19,22,3
 *
 * Moreover, the timestamps are not sorted
 */
void printCSVBulk(pallas::ThreadReader* readers, size_t n) {
  static bool first_line = true;
  for (size_t i = 0; i < n; i ++) {
    auto& reader = readers[i];
    std::map<pallas::Sequence*, std::string> sequence_names;
    reader.guessSequencesNames(sequence_names);

    // iterate over the sequences (ignoring sequence 0), and dump their timestamps
    for(int i=1; i<reader.thread_trace->nb_sequences; i++) {
      auto* s = &reader.thread_trace->sequences[i];
      const auto &seq_name = sequence_names[s];

      pallas_duration_t duration = s->durations->at(0);
      pallas_timestamp_t ts = s->timestamps->at(0);

      for(int occurrence_id = 0; occurrence_id < s->durations->size; occurrence_id++) {
        if(s->type != pallas::SEQUENCE_BLOCK) {
          continue;
        }
        pallas_duration_t duration = s->durations->at(occurrence_id);
        pallas_timestamp_t ts = s->timestamps->at(occurrence_id);

        if (first_line) {
            std::cout << "Thread,Function,Start,Finish,Duration\n";
            first_line = false;
        }

        std::cout << reader.thread_trace->getName() << ",";
        std::cout << seq_name << "," << ts << "," << ts + duration << "," << duration << "\n";
      }
    }
  }
}

void printThread(pallas::Thread *thread) {
    size_t last_timestamp = 0;
    if (thread_to_print >= 0 && thread->id != thread_to_print) {
        return;
    }
    auto reader = pallas::ThreadReader(thread->archive, thread->id, PALLAS_READ_FLAG_UNROLL_ALL);
    _print_thread_banner(thread);
    _print_header();
    for (auto current_token = reader.pollCurToken();
         current_token != pallas::INVALID_TOKEN;
         current_token = reader.getNextToken()) {
        if (current_token.type == pallas::TypeEvent) {
            auto event = reader.getEventOccurrence(current_token,reader.getCurrentTokenCount(current_token));
            pallas_assert_inferior_equal(last_timestamp, event.timestamp);
            pallas_assert_equals(event.timestamp, reader.currentState.currentFrame->current_timestamp);
            last_timestamp = event.timestamp;
            printEvent(reader.thread_trace, current_token, event);
        }
    }
}

void printIntervals(pallas::GlobalArchive& trace) {
  printf("PrintInterval(nb_intervals=%d)\n", nb_intervals);
  for (auto* thread : trace.getThreadList()) {

    pallas_timestamp_t start = thread->getFirstTimestamp();
    pallas_timestamp_t end = thread->getLastTimestamp();
    std::map<std::tuple<pallas::Token,std::string>, pallas_duration_t> m = thread->getSnapshotViewFast(start, end);

    pallas_duration_t interval_duration = end-start;
    pallas_duration_t sum_duration = 0;
    for (auto it = m.begin(); it != m.end(); it++) {
      std::tuple<pallas::Token,std::string> tuple = it->first;
      pallas::Token t = std::get<pallas::Token>(tuple);
      std::string sequence_name = std::get<std::string>(tuple);
      pallas_duration_t d = it->second;
      sum_duration += d;
      std::cout << thread->getTokenString(t) << ": "<<d<<"\t"<< sequence_name<<"\n";
    }

    std::cout<<"total duration:    " <<sum_duration<<"\n";
    std::cout<<"Interval duration: " <<interval_duration<<"\n";
    std::cout<<"Start timestamp:   " <<start<<"\n";
    std::cout<<"End timestamp:     " <<end<<"\n";
    return;
  }
  return;
}

void printTrace(pallas::GlobalArchive& trace) {
    if (per_thread) {
        _compute_time_column_widths(trace);
        for (auto* thread : trace.getThreadList()) {
            printThread(thread);
        }
        return;
    }
    std::map<pallas::ThreadReader*, struct thread_data> threads_data;

    if (!flamegraph && !csv && !csv_bulk) {
        _compute_thread_column_width(trace);
        _compute_time_column_widths(trace);
        _print_header();
    }
    pallas::MultiThreadReader reader = pallas::MultiThreadReader(trace);

    if (csv || flamegraph) {
        DOFOR(i, reader.n_threads) {
            threads_data[&reader.readers[i]] = {};
        }
    }

    if (csv_bulk) {
        printCSVBulk(reader.readers, reader.n_threads);
        return;
    }

    for (auto token = reader.pollCurToken(); token != pallas::INVALID_TOKEN; token = reader.getNextToken()) {
        auto cur_reader = reader.current_reader;
        if (token.type == pallas::TypeEvent) {
            if (flamegraph) {
                auto e = cur_reader->getEventOccurrence(token, cur_reader->getCurrentTokenCount(token));
                printFlame(threads_data, cur_reader, e);
            } else if (csv) {
                auto e = cur_reader->getEventOccurrence(token, cur_reader->getCurrentTokenCount(token));
                printCSV(threads_data, cur_reader, e);
            } else {
                printEvent(cur_reader->thread_trace, token, cur_reader->getEventOccurrence(token, cur_reader->getCurrentTokenCount(token)));
            }
        }
    }
}

static std::string structure_indent[64]; // Arbitrary default since too much indent wouldn't display properly anyways
std::string getCurrentIndent(const pallas::ThreadReader& tr) {
  if (tr.currentState.current_frame_index <= 0) {
    return "";
  }
  const auto t = tr.pollCurToken();
  std::string current_indent;
  bool isLastOfSeq = tr.isEndOfCurrentBlock();
  structure_indent[tr.currentState.current_frame_index - 1] = (isLastOfSeq ? "╰" : "├");
    DOFOR(i, tr.currentState.current_frame_index) {
      current_indent += structure_indent[i];
    }
    if (t.type != pallas::TypeEvent) {
      if (t.type == pallas::TypeSequence && tr.thread_trace->getSequence(t)->type == pallas::SEQUENCE_BLOCK) {
        current_indent += "┬"; //"─";
      } else {
        current_indent += "┬";
      }
//      current_indent += ((t.type == pallas::TypeSequence && e->sequence_occurrence.sequence->isFunctionSequence(thread))
//                         || (isInLoop && !explore_loop_sequences)) ? "─" : "┬";
    } else {
      current_indent += "─";
    }
    structure_indent[tr.currentState.current_frame_index - 1] = isLastOfSeq ? " " : "│";
    return current_indent;
}

void printThreadStructure(pallas::ThreadReader& tr) {
    _print_thread_banner(tr.thread_trace);
    _print_header();
    size_t last_timestamp = 0;
    auto current_token = tr.pollCurToken();
    while (true) {
        _print_structure_cell(getCurrentIndent(tr) + tr.thread_trace->getTokenString(current_token));
        if (current_token.type == pallas::TypeEvent) {
            auto occ = tr.getEventOccurrence(current_token, tr.currentState.currentFrame->tokenCount[current_token]);
            pallas_assert_inferior_equal(last_timestamp, occ.timestamp);
            pallas_assert_equals(occ.timestamp, tr.currentState.currentFrame->current_timestamp);
            last_timestamp = occ.timestamp;
            printEvent(tr.thread_trace, current_token, occ);
        } else if (current_token.type == pallas::TypeSequence) {
            auto occ = tr.getSequenceOccurrence(current_token, tr.currentState.currentFrame->tokenCount[current_token]);
            pallas_assert_inferior_equal(last_timestamp, occ.timestamp);
            pallas_assert_equals(occ.timestamp, tr.currentState.currentFrame->current_timestamp);
            last_timestamp = occ.timestamp;
            _print_timestamp(occ.timestamp);
            if (_durations_shown()) {
                _print_duration(tr.thread_trace->getSequence(current_token)->durations->at(tr.currentState.currentFrame->tokenCount[current_token]));
            }
            std::cout << std::endl;
        } else if (current_token.type == pallas::TypeLoop) {
            _print_blank_timestamp();
            if (_durations_shown()) {
                _print_duration(tr.getLoopDuration(current_token));
            }
            std::cout << std::endl;
        }
        auto next_token = tr.getNextToken();
        if (!next_token.isValid())
            break;
        current_token = next_token;
    }
}

void printStructure(const int flags, pallas::GlobalArchive& trace) {
  _compute_time_column_widths(trace);
  for (auto * thread: trace.getThreadList()) {
      if(thread_to_print >= 0 && thread->id != thread_to_print) continue;
      auto tr = pallas::ThreadReader(
        thread->archive,
        thread->id,
        flags
        );
      printThreadStructure(tr);
  }
}

void usage(const char* prog_name) {
  std::cout << "Usage : " << prog_name << " [options] <trace file>" << std::endl;
  std::cout << "\t" << "-h" << "\t" << "Show this help and exit" << std::endl;
  std::cout << "\t" << "-v" << "\t" << "Enable verbose mode" << std::endl;
  std::cout << "\t" << "-T" << "\t" << "Enable per thread mode" << std::endl;
  std::cout << "\t" << "-d" << "\t" << "Show durations" << std::endl;
  std::cout << "\t" << "-t" << "\t" << "Hide timestamps" << std::endl;
  std::cout << "\t" << "-S" << "\t" << "Enable structure mode (per thread mode only)" << std::endl;
  std::cout << "\t" << "-s" << "\t" << "Do not unroll sequences (structure mode only)" << std::endl;
  std::cout << "\t" << "-l" << "\t" << "Do not unroll loops (structure mode only)" << std::endl;
  std::cout << "\t" << "--thread thread_id" << "\t" << "Only print thread <thread_id>" << std::endl;
  std::cout << "\t" << "-i <n>" << "\t" << "Split the trace in n intervals and prints profiles for each interval" << std::endl;
  std::cout << "\t" << "-f" << "\t" << "Generate a flamegraph file" << std::endl;
  std::cout << "\t" << "-c" << "\t" << "Generate a csv file" << std::endl;
  std::cout << "\t" << "-cb"<< "\t" << "Generate a csv file (bulk mode)" << std::endl;
}

int main(const int argc, char* argv[]) {
  int flags = PALLAS_READ_FLAG_UNROLL_ALL;
  char* trace_name = nullptr;

  for (int nb_opts = 1; nb_opts < argc; nb_opts++) {
    if (!strcmp(argv[nb_opts], "-v")) {
      pallas_debug_level_set(pallas::DebugLevel::Debug);
    } else if (!strcmp(argv[nb_opts], "-h") || !strcmp(argv[nb_opts], "-?")) {
      usage(argv[0]);
      return EXIT_SUCCESS;
    } else if (!strcmp(argv[nb_opts], "-v")) {
      pallas_debug_level_set(pallas::DebugLevel::Debug);
    } else if (!strcmp(argv[nb_opts], "-T")) {
      per_thread = true;
    } else if (!strcmp(argv[nb_opts], "-d")) {
      show_durations = true;
    } else if (!strcmp(argv[nb_opts], "-t")) {
      show_timestamps = false;
    } else if (!strcmp(argv[nb_opts], "-S")) {
      show_structure = true;
    } else if (!strcmp(argv[nb_opts], "-s")) {
      flags &= ~PALLAS_READ_FLAG_UNROLL_SEQUENCE;
    } else if (!strcmp(argv[nb_opts], "-l")) {
      flags &= ~PALLAS_READ_FLAG_UNROLL_LOOP;
    } else if (!strcmp(argv[nb_opts], "-i")) {
      nb_opts++;
      nb_intervals = atoi(argv[nb_opts]);
    } else if (!strcmp(argv[nb_opts], "-f")) {
      flamegraph = true;
    } else if (!strcmp(argv[nb_opts], "-c")) {
      csv = true;
    } else if (!strcmp(argv[nb_opts], "-cb")) {
      csv_bulk = true;
    } else if (!strcmp(argv[nb_opts], "--thread")) {
      per_thread = true;
      thread_to_print = atoi(argv[nb_opts+1]);
      nb_opts++;
    } else {
      /* Unknown parameter name. It's probably the trace's path name. We can stop
       * parsing the parameter list.
       */
      trace_name = argv[nb_opts];
    }
  }

  if (trace_name == nullptr) {
    std::cout << "Missing trace file" << std::endl;
    usage(argv[0]);
    return EXIT_SUCCESS;
  }

  auto trace = pallas_open_trace(trace_name);
  if(trace == nullptr)
    return EXIT_FAILURE;

  if(nb_intervals>0) {
    printIntervals(*trace);
  } else if (show_structure)
    printStructure(flags, *trace);
  else
    printTrace(*trace);

  delete trace;
  return EXIT_SUCCESS;
}

/* -*-
   mode: c;
   c-file-style: "k&r";
   c-basic-offset 2;
   tab-width 2 ;
   indent-tabs-mode nil
   -*- */
