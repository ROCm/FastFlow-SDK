// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include <iosfwd>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace fastflow_sdk {

enum class Status { kPass, kFail, kError };

struct Check {
  std::string id;
  Status status = Status::kPass;
  std::string message;
  nlohmann::json details = nlohmann::json::object();
};

struct ProductInfo {
  std::string version;
  std::string source_revision;
  std::string build_platform;
};

struct Report {
  int schema_version = 1;
  std::string command;
  Status status = Status::kPass;
  ProductInfo product;
  std::vector<Check> checks;
  nlohmann::json data = nlohmann::json::object();
  // Human output prints data only with --verbose; JSON always carries it.
  bool data_is_detail = false;
};

struct HumanOptions {
  bool verbose = false;
  bool color = false;
};

const char* StatusName(Status status);
int ExitCode(const Report& report);
nlohmann::json ToJson(const Report& report);
void RenderJson(const Report& report, std::ostream& output,
                bool indent = false);
void RenderHuman(const Report& report, std::ostream& output,
                 const HumanOptions& options);
void AddCheck(Report& report, Check check);
Report MakeReport(std::string command);

}  // namespace fastflow_sdk
