// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include <cassert>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "fastflow_sdk/build_config.h"
#include "fastflow_sdk/command.h"
#include "fastflow_sdk/platform.h"
#include "fastflow_sdk/report.h"
#include "fastflow_sdk/sha256.h"

static_assert(NLOHMANN_JSON_VERSION_MAJOR == 3);
static_assert(NLOHMANN_JSON_VERSION_MINOR == 12);
static_assert(NLOHMANN_JSON_VERSION_PATCH == 0);

int main() {
  using fastflow_sdk::ParseInvocation;

  auto before = ParseInvocation(
      {"--json", "--runtime", "runtime", "doctor", "--verbose"});
  assert(before.invocation);
  assert(before.invocation->command == "doctor");
  assert(before.invocation->json);
  assert(before.invocation->verbose);
  assert(before.invocation->runtime_path->string() == "runtime");
  const fastflow_sdk::Report verbose_report =
      fastflow_sdk::RunCommand(*before.invocation);
  assert(verbose_report.data.contains("diagnostics"));

  auto after = ParseInvocation({"doctor", "--json", "--runtime=runtime"});
  assert(after.invocation);
  assert(after.invocation->json);
  assert(after.invocation->runtime_path->string() == "runtime");

  assert(!ParseInvocation({"--runtime"}).invocation);
  const auto external_before =
      ParseInvocation({"--json", "qualify", "--profile", "models"});
  const auto external_after =
      ParseInvocation({"qualify", "--profile", "models", "--json"});
  assert(external_before.invocation && external_after.invocation);
  assert(external_before.invocation->json && external_after.invocation->json);
  assert(external_before.invocation->arguments ==
         external_after.invocation->arguments);
  assert(external_before.invocation->arguments ==
         std::vector<std::string>({"--profile", "models"}));
  assert(ParseInvocation({"qualify", "--help"}).invocation->arguments ==
         std::vector<std::string>({"--help"}));
  assert(!ParseInvocation({"Uppercase"}).invocation);
  assert(!ParseInvocation({"../qualify"}).invocation);
  assert(!ParseInvocation({"probe", "unexpected"}).invocation);
  assert(ParseInvocation({"plugin", "list"}).invocation);
  assert(!ParseInvocation({"plugin"}).invocation);
  assert(!ParseInvocation({"plugin", "run"}).invocation);
  assert(ParseInvocation({"powermode"}).invocation);
  assert(ParseInvocation({"powermode", "performance"}).invocation);
  assert(!ParseInvocation({"powermode", "invalid"}).invocation);
  assert(!ParseInvocation({"powermode", "performance", "turbo"}).invocation);
  assert(fastflow_sdk::ParsePowerMode("PERFORMANCE") ==
         fastflow_sdk::PowerMode::kPerformance);
  assert(fastflow_sdk::PowerModeName(fastflow_sdk::PowerMode::kPowerSaver) ==
         "powersaver");
  assert(fastflow_sdk::PowerModeFromValue(4) ==
         fastflow_sdk::PowerMode::kTurbo);
  assert(!fastflow_sdk::PowerModeFromValue(5));

  fastflow_sdk::Report report = fastflow_sdk::MakeReport("doctor");
  fastflow_sdk::AddCheck(report, {"runtime.library.load",
                                  fastflow_sdk::Status::kFail,
                                  "quote: \" slash: \\\\ newline:\n",
                                  {}});
  assert(fastflow_sdk::ExitCode(report) == 1);
  const nlohmann::json value = fastflow_sdk::ToJson(report);
  assert(value.at("schema_version") == 1);
  assert(value.at("status") == "fail");
  assert(value.at("product").at("version") == FASTFLOW_SDK_VERSION);

  std::ostringstream output;
  fastflow_sdk::RenderJson(report, output);
  const nlohmann::json reparsed = nlohmann::json::parse(output.str());
  assert(reparsed == value);
  assert(output.str().find('\n') == output.str().size() - 1);
  std::ostringstream indented;
  fastflow_sdk::RenderJson(report, indented, true);
  assert(nlohmann::json::parse(indented.str()) == value);
  assert(indented.str().find("\n  \"checks\"") != std::string::npos);

  fastflow_sdk::Report detailed = fastflow_sdk::MakeReport("doctor");
  fastflow_sdk::AddCheck(
      detailed, {"package.manifest", fastflow_sdk::Status::kPass, "", {}});
  fastflow_sdk::AddCheck(
      detailed,
      {"runtime.library.load", fastflow_sdk::Status::kFail, "missing", {}});
  detailed.data["probe"] = {{"marker_fact", 1}};
  detailed.data_is_detail = true;
  std::ostringstream quiet;
  fastflow_sdk::RenderHuman(detailed, quiet, {});
  const std::string quiet_text = quiet.str();
  assert(quiet_text.find("marker_fact") == std::string::npos);
  assert(quiet_text.find("--verbose") != std::string::npos);
  const std::string summary = "fastflow doctor: fail (1 of 2 checks passed)\n";
  assert(quiet_text.find(summary) != std::string::npos);
  assert(quiet_text.rfind("fastflow doctor:") == quiet_text.find(summary));
  const std::string failure =
      "Did not pass:\n  [fail] runtime.library.load: missing\n    "
      "https://rocm.github.io/FastFlow-SDK/reference/troubleshooting/"
      "#runtime-library-load\n";
  assert(quiet_text.find(failure) != std::string::npos);
  assert(quiet_text.find(failure) > quiet_text.find(summary));
  assert(quiet_text.find("[pass] package.manifest") < quiet_text.find(summary));
  assert(quiet_text.find("[pass] package.manifest", quiet_text.find(summary)) ==
         std::string::npos);
  std::ostringstream loud;
  fastflow_sdk::RenderHuman(detailed, loud, {true, false});
  assert(loud.str().find("marker_fact") != std::string::npos);
  assert(loud.str().find("marker_fact") < loud.str().find(summary));
  assert(loud.str().find('\x1b') == std::string::npos);
  detailed.data_is_detail = false;
  detailed.data["devices"] = nlohmann::json::array(
      {{{"name", "npu"},
        {"firmware", nlohmann::json::array({{{"release", "1.1"}}})}}});
  detailed.data["candidates"] = nlohmann::json::array({"a.dll"});
  detailed.data["load_errors"] = nlohmann::json::array();
  detailed.data["path"] = nullptr;
  detailed.data["state"] = "";
  std::ostringstream primary;
  fastflow_sdk::RenderHuman(detailed, primary, {});
  const std::string primary_text = primary.str();
  assert(primary_text.find("Details:\n") != std::string::npos);
  assert(primary_text.find("  candidates:\n    - a.dll\n") !=
         std::string::npos);
  assert(primary_text.find("  devices:\n    - firmware:\n        - release: "
                           "1.1\n      name: npu\n") != std::string::npos);
  assert(primary_text.find("  load_errors: none\n") != std::string::npos);
  assert(primary_text.find("  path: none\n") != std::string::npos);
  assert(primary_text.find("  state: none\n") != std::string::npos);
  assert(primary_text.find("  probe:\n    marker_fact: 1\n") !=
         std::string::npos);
  assert(primary_text.find('{') == std::string::npos);
  std::ostringstream colored;
  fastflow_sdk::RenderHuman(detailed, colored, {false, true});
  assert(colored.str().find("[\x1b[31mfail\x1b[0m]") != std::string::npos);
  assert(colored.str().find("[\x1b[32mpass\x1b[0m]") != std::string::npos);

  fastflow_sdk::Report error = fastflow_sdk::MakeReport("probe");
  fastflow_sdk::AddCheck(error, {"internal.error",
                                 fastflow_sdk::Status::kError,
                                 "synthetic failure",
                                 {}});
  assert(fastflow_sdk::ExitCode(error) == 2);
  assert(nlohmann::json::parse(fastflow_sdk::ToJson(error).dump()).is_object());
  assert(fastflow_sdk::Sha256Hex(std::vector<std::uint8_t>{'a', 'b', 'c'}) ==
         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  nlohmann::json fixture = {
      {"schema_version", 1U},
      {"xadx_version", 1U},
      {"name", "test"},
      {"target", "npu2"},
      {"export", "entry"},
      {"producer",
       {{"artifacts",
         {{"xadx_sha256", "x"},
          {"input_sha256", "i"},
          {"expected_sha256", "o"}}}}},
      {"dispatch",
       {{"workgroup_count", {1U, 1U, 1U}},
        {"workgroup_size", {1U, 1U, 1U}},
        {"subgroup_size", 0U},
        {"constant_byte_length", 0U},
        {"export_binding_count", nullptr}}},
      {"buffers",
       {{{"name", "input"},
         {"direction", "input"},
         {"dtype", "int32"},
         {"shape", {1U}},
         {"byte_length", 4U},
         {"generator", {{"kind", "iota_i32"}, {"start", 1}}}},
        {{"name", "output"},
         {"direction", "output"},
         {"dtype", "int32"},
         {"shape", {1U}},
         {"byte_length", 4U},
         {"generator",
          {{"kind", "add_i32_scalar"}, {"source", "input"}, {"scalar", 1}}}}}}};
  assert(fastflow_sdk::HasValidSelfTestFixtureTypes(fixture));
  assert(fastflow_sdk::HasValidSelfTestFixtureTypes(
      nlohmann::json::parse(fixture.dump())));
  nlohmann::json fixture_with_stale_file = fixture;
  fixture_with_stale_file["buffers"][0]["input"] = "input.bin";
  assert(!fastflow_sdk::HasValidSelfTestFixtureTypes(fixture_with_stale_file));
  fixture["buffers"][0]["byte_length"] = -4;
  assert(!fastflow_sdk::HasValidSelfTestFixtureTypes(fixture));
  fixture["buffers"][0]["byte_length"] = "4";
  assert(!fastflow_sdk::HasValidSelfTestFixtureTypes(fixture));
  return 0;
}
