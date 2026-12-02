// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "fastflow_sdk/report.h"

#include <algorithm>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "fastflow_sdk/build_config.h"

namespace fastflow_sdk {

const char* StatusName(Status status) {
  switch (status) {
    case Status::kPass:
      return "pass";
    case Status::kFail:
      return "fail";
    case Status::kError:
      return "error";
  }
  return "error";
}

int ExitCode(const Report& report) {
  return report.status == Status::kPass
             ? 0
             : (report.status == Status::kFail ? 1 : 2);
}

nlohmann::json ToJson(const Report& report) {
  nlohmann::json checks = nlohmann::json::array();
  for (const Check& check : report.checks) {
    nlohmann::json value = {
        {"id", check.id},
        {"status", StatusName(check.status)},
        {"message", check.message},
    };
    if (!check.details.empty()) {
      value["details"] = check.details;
    }
    checks.push_back(std::move(value));
  }
  nlohmann::json result = {
      {"schema_version", report.schema_version},
      {"command", report.command},
      {"status", StatusName(report.status)},
      {"product",
       {
           {"version", report.product.version},
           {"source_revision", report.product.source_revision},
           {"build_platform", report.product.build_platform},
       }},
      {"checks", std::move(checks)},
  };
  if (!report.data.empty()) {
    result["data"] = report.data;
  }
  return result;
}

void RenderJson(const Report& report, std::ostream& output) {
  output << ToJson(report).dump() << '\n';
}

namespace {

constexpr const char* kTroubleshootingUrl =
    "https://rocm.github.io/FastFlow-SDK/reference/troubleshooting/";

// Matches the anchors build_tools/docs/cli.py generates for each check ID.
std::string TroubleshootingAnchor(const std::string& check_id) {
  std::string anchor = check_id;
  std::replace(anchor.begin(), anchor.end(), '.', '-');
  std::replace(anchor.begin(), anchor.end(), '_', '-');
  return anchor;
}

void RenderCheck(const Check& check, std::ostream& output) {
  output << "  [" << StatusName(check.status) << "] " << check.id;
  if (!check.message.empty()) {
    output << ": " << check.message;
  }
  output << '\n';
}

}  // namespace

void RenderHuman(const Report& report, std::ostream& output, bool verbose) {
  output << "fastflow " << report.command << ": " << StatusName(report.status)
         << '\n';
  output << "  version: " << report.product.version << '\n';
  output << "  source revision: " << report.product.source_revision << '\n';
  std::vector<const Check*> not_passed;
  for (const Check& check : report.checks) {
    if (check.status != Status::kPass) {
      not_passed.push_back(&check);
    }
    RenderCheck(check, output);
  }
  const std::size_t passed = report.checks.size() - not_passed.size();
  const bool show_data =
      !report.data.empty() && (verbose || !report.data_is_detail);
  if (show_data) {
    output << report.data.dump(2) << '\n';
  }
  if (report.checks.empty()) {
    return;
  }
  output << "\nfastflow " << report.command << ": " << StatusName(report.status)
         << " (" << passed << " of " << report.checks.size()
         << " checks passed)\n";
  if (!not_passed.empty()) {
    output << "Did not pass:\n";
    for (const Check* check : not_passed) {
      RenderCheck(*check, output);
      output << "    " << kTroubleshootingUrl << '#'
             << TroubleshootingAnchor(check->id) << '\n';
    }
  }
  if (!show_data && !report.data.empty()) {
    output << "Add --verbose for the device and driver details, or --json "
              "for the full report.\n";
  }
}

void AddCheck(Report& report, Check check) {
  if (check.status == Status::kError) {
    report.status = Status::kError;
  } else if (check.status == Status::kFail && report.status == Status::kPass) {
    report.status = Status::kFail;
  }
  report.checks.push_back(std::move(check));
}

Report MakeReport(std::string command) {
  Report report;
  report.command = std::move(command);
  report.product.version = FASTFLOW_SDK_VERSION;
  report.product.source_revision = FASTFLOW_SDK_SOURCE_REVISION;
  report.product.build_platform = FASTFLOW_SDK_BUILD_PLATFORM;
  return report;
}

}  // namespace fastflow_sdk
