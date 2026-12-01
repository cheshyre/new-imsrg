// SPDX-License-Identifier: GPL-3.0-only
// Copyright 2026 The imsrg authors

// Tests of the debug keys run.compat_enable / run.compat_disable
// (design/16 run.compat_*, design/50 section 5).
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include "imsrg/basis/model_space.h"
#include "imsrg/driver/config/compat.h"
#include "imsrg/driver/config/resolve.h"
#include "imsrg/driver/config/toml_reader.h"
#include "imsrg/driver/config/writer.h"
#include "imsrg/driver/pipeline/checkpoint.h"
#include "imsrg/driver/pipeline/operator_frame.h"
#include "imsrg/driver/pipeline/prepared_state.h"
#include "imsrg/driver/transform/transform_task.h"

namespace imsrg::driver {
namespace {

/// Resolves a minimal config with `run_lines` added to its [run] table.
ResolveResult ResolveRun(const std::string& run_lines) {
  const std::string text =
      "[run]\n" + run_lines +
      "\n[basis]\nemax = 4\nhw = 16\n[reference]\nnucleus = \"O16\"\n"
      "[interaction.two_body]\nfile = \"x.me2j\"\ne1max = 14\n";
  RawTree tree;
  const ConfigIssues read = ReadTomlString(text, "test", tree);
  EXPECT_TRUE(read.empty());
  return Resolve(tree, ResolveOptions{false, false});
}

bool HasIssueWith(const ConfigIssues& issues, const std::string& key,
                  const std::string& text) {
  return std::any_of(issues.begin(), issues.end(), [&](const ConfigIssue& i) {
    return i.key_path == key && i.ToString().find(text) != std::string::npos;
  });
}

TEST(Compat, enable_on_profile_none_sets_exactly_that_option) {
  const auto r =
      ResolveRun("compat_enable = [\"tensor_no_fork_diagonal_bug\"]");
  ASSERT_FALSE(HasErrors(r.issues));
  CompatOptions expect;
  expect.tensor_no_fork_diagonal_bug = true;
  EXPECT_TRUE(EffectiveCompatOptions(r.config) == expect);
  EXPECT_TRUE(EffectiveCompatOptions(r.config.run) == expect);
}

TEST(Compat, disable_on_fork_profile_clears_exactly_that_option) {
  const auto r = ResolveRun(
      "compat = \"imsrg_fork_79e9330\"\n"
      "compat_disable = [\"tokyo_writer_fork_79e9330\"]");
  ASSERT_FALSE(HasErrors(r.issues));
  CompatOptions expect = CompatOptionsFor(Compat::kImsrgFork79e9330);
  expect.tokyo_writer_fork_79e9330 = false;
  EXPECT_TRUE(EffectiveCompatOptions(r.config) == expect);
}

TEST(Compat, each_name_flips_exactly_its_own_field) {
  const auto names = CompatOptionNames();
  ASSERT_EQ(names.size(), 7u);
  CompatOptions all;
  for (const auto n : names) {
    CompatOptions o;
    ASSERT_TRUE(SetCompatOption(o, n, true)) << n;
    EXPECT_FALSE(o == CompatOptions{}) << n;
    // Setting any other name changes a different field.
    for (const auto m : names) {
      if (m == n) continue;
      CompatOptions p;
      ASSERT_TRUE(SetCompatOption(p, m, true));
      EXPECT_FALSE(p == o) << n << " " << m;
    }
    ASSERT_TRUE(SetCompatOption(all, n, true));
    ASSERT_TRUE(SetCompatOption(o, n, false));
    EXPECT_TRUE(o == CompatOptions{}) << n;
  }
  EXPECT_TRUE(all == CompatOptionsFor(Compat::kImsrgFork79e9330));
  CompatOptions o;
  EXPECT_FALSE(SetCompatOption(o, "nope", true));
  EXPECT_TRUE(o == CompatOptions{});
}

TEST(Compat, unknown_name_is_a_config_error) {
  const auto r = ResolveRun("compat_enable = [\"fork_step_default\"]");
  EXPECT_TRUE(HasErrors(r.issues));
  EXPECT_TRUE(HasIssueWith(r.issues, "run.compat_enable", "fork_step_default"));
  EXPECT_TRUE(
      HasIssueWith(r.issues, "run.compat_enable", "fork_operator_file_names"));
  const auto d = ResolveRun("compat_disable = [\"bogus\"]");
  EXPECT_TRUE(HasIssueWith(d.issues, "run.compat_disable", "bogus"));
}

TEST(Compat, name_in_both_lists_is_an_error) {
  const auto r = ResolveRun(
      "compat_enable = [\"fork_step_defaults\"]\n"
      "compat_disable = [\"fork_step_defaults\"]");
  EXPECT_TRUE(HasErrors(r.issues));
  EXPECT_TRUE(
      HasIssueWith(r.issues, "run.compat_disable", "fork_step_defaults"));
}

TEST(Compat, enabled_step_defaults_resolve_domega_0p2) {
  EXPECT_EQ(ResolveRun("").config.imsrg.step.domega, 0.1);
  const auto r = ResolveRun("compat_enable = [\"fork_step_defaults\"]");
  ASSERT_FALSE(HasErrors(r.issues));
  EXPECT_EQ(r.config.imsrg.step.domega, 0.2);
  const auto off = ResolveRun(
      "compat = \"imsrg_fork_79e9330\"\n"
      "compat_disable = [\"fork_step_defaults\"]");
  EXPECT_EQ(off.config.imsrg.step.domega, 0.1);
}

TEST(Compat, writer_round_trip_keeps_both_lists) {
  const auto r = ResolveRun(
      "compat_enable = [\"fork_step_defaults\", \"tensor_ninej_threshold_1e8\"]"
      "\ncompat_disable = [\"fork_operator_file_names\"]");
  ASSERT_FALSE(HasErrors(r.issues));
  const std::string text = ToToml(r.config, false);
  RawTree tree;
  ASSERT_TRUE(ReadTomlString(text, "rt", tree).empty());
  const auto back = Resolve(tree, ResolveOptions{false, false});
  ASSERT_FALSE(HasErrors(back.issues));
  EXPECT_EQ(back.config.run.compat_enable, r.config.run.compat_enable);
  EXPECT_EQ(back.config.run.compat_disable, r.config.run.compat_disable);
  EXPECT_EQ(back.config.run.compat_enable.size(), 2u);
  // The default config writes empty lists.
  const std::string def = ToToml(ResolveRun("").config, false);
  EXPECT_NE(def.find("compat_enable = []"), std::string::npos);
  EXPECT_NE(def.find("compat_disable = []"), std::string::npos);
}

TEST(Compat, hashes_ignore_the_debug_keys) {
  RunConfig base = ResolveRun("").config;
  base.reference.nucleus = "Al27";
  base.valence.space = "sd-shell";
  RunConfig c = base;
  c.run.compat_enable = {"fork_step_defaults", "tensor_no_fork_diagonal_bug"};
  c.run.compat_disable = {"fork_operator_file_names"};
  EXPECT_EQ(pipeline::FlowConfigHash(c), pipeline::FlowConfigHash(base));
  EXPECT_EQ(pipeline::PreparationHash(c), pipeline::PreparationHash(base));
  // The run.compat profile still enters the hashes (unchanged behaviour).
  c = base;
  c.run.compat = Compat::kImsrgFork79e9330;
  EXPECT_NE(pipeline::FlowConfigHash(c), pipeline::FlowConfigHash(base));
}

TEST(Compat, transform_output_name_uses_effective_options) {
  RunConfig cfg;
  transform::TransformContext ctx;
  ctx.config = &cfg;
  ctx.out_dir = "out";
  ctx.stem = "int";
  EXPECT_EQ(transform::TransformOutputPath(ctx, "TCM", false),
            std::filesystem::path("out/int_TCM.snt"));
  cfg.run.compat_enable = {"fork_operator_file_names"};
  EXPECT_EQ(transform::TransformOutputPath(ctx, "TCM", false),
            std::filesystem::path("out/intTCM.snt"));
  EXPECT_EQ(transform::TransformOutputPath(ctx, "FM2p_150", true),
            std::filesystem::path("out/intFM2p_150_2b.snt"));
  cfg.run.compat = Compat::kImsrgFork79e9330;
  cfg.run.compat_enable.clear();
  cfg.run.compat_disable = {"fork_operator_file_names"};
  EXPECT_EQ(transform::TransformOutputPath(ctx, "TCM", false),
            std::filesystem::path("out/int_TCM.snt"));
}

TEST(SntCutoff, ReachesTheTensorWriterThroughWriteTensorSnt) {
  auto write = [](const std::string& key, const std::string& tag) {
    RunConfig c = ResolveOutput(key).config;
    pipeline::OperatorFrame frame;
    frame.ms_bare = basis::ModelSpace::FromNames({.emax = 2, .lmax = 2}, 16.0,
                                                 "O16", "sd-shell");
    frame.mass_number = 16;
    op::OperatorSpec spec;
    spec.rank_J = 2;
    op::Operator O(frame.ms_bare, spec);
    const auto valence = frame.ms_bare->partition().valence();
    // A one-body element between the default threshold and 1e-9 (and no
    // other element): only the absolute mode writes a row.
    O.one_body().set_element(valence[0], valence[0], 1.0e-12);
    O.SyncToDevice();
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / ("imsrg_snt_cutoff_" + tag);
    pipeline::WriteTensorSnt(path, O, c, frame);
    std::ifstream in(path);
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return text;
  };
  const std::string def = write("", "def");
  const std::string dev = write("snt_cutoff = \"devel\"", "dev");
  const std::string hi = write("snt_cutoff_threshold = 1.0e-9", "hi");
  EXPECT_NE(def.find("0.0000000000010000"), std::string::npos);
  EXPECT_EQ(dev.find("0.0000000000010000"), std::string::npos);
  EXPECT_EQ(hi.find("0.0000000000010000"), std::string::npos);
}

}  // namespace
}  // namespace imsrg::driver

namespace imsrg::driver {
namespace {

/// Resolves a minimal config with `lines` as the [output] table and
/// `run_lines` as the [run] table.
ResolveResult ResolveOutput(const std::string& lines,
                            const std::string& run_lines = "") {
  const std::string text =
      "[run]\n" + run_lines + "\n[output]\n" + lines +
      "\n[basis]\nemax = 4\nhw = 16\n[reference]\nnucleus = \"O16\"\n"
      "[interaction.two_body]\nfile = \"x.me2j\"\ne1max = 14\n";
  RawTree tree;
  EXPECT_TRUE(ReadTomlString(text, "test", tree).empty());
  return Resolve(tree, ResolveOptions{false, false});
}

TEST(SntCutoff, DefaultIsAbsoluteAndDevelRoundTrips) {
  const ResolveResult def = ResolveOutput("");
  EXPECT_EQ(def.config.output.snt_cutoff, io::SntCutoff::kAbsolute);
  EXPECT_EQ(def.config.output.snt_cutoff_threshold, 1.0e-14);
  EXPECT_NE(ToToml(def.config, false).find("snt_cutoff = \"absolute\""),
            std::string::npos);
  const ResolveResult cust = ResolveOutput("snt_cutoff_threshold = 1.0e-12");
  EXPECT_EQ(cust.config.output.snt_cutoff_threshold, 1.0e-12);
  const ResolveResult dev = ResolveOutput("snt_cutoff = \"devel\"");
  EXPECT_EQ(dev.config.output.snt_cutoff, io::SntCutoff::kDevel);
  const ResolveResult abs = ResolveOutput("snt_cutoff = \"absolute\"");
  EXPECT_EQ(abs.config.output.snt_cutoff, io::SntCutoff::kAbsolute);
  const std::string text = ToToml(abs.config, false);
  EXPECT_NE(text.find("snt_cutoff = \"absolute\""), std::string::npos);
  RawTree tree;
  ASSERT_TRUE(ReadTomlString(text, "rt", tree).empty());
  const ResolveResult back = Resolve(tree, ResolveOptions{false, false});
  EXPECT_EQ(back.config.output.snt_cutoff, io::SntCutoff::kAbsolute);
}

TEST(SntCutoff, UnknownValueIsAnError) {
  const ResolveResult r = ResolveOutput("snt_cutoff = \"relative\"");
  EXPECT_TRUE(HasIssueWith(r.issues, "output.snt_cutoff", "relative"));
}

TEST(SntCutoff, AbsoluteIsRejectedWithTheForkWriter) {
  const ResolveResult r = ResolveOutput("snt_cutoff = \"absolute\"",
                                        "compat = \"imsrg_fork_79e9330\"");
  EXPECT_TRUE(HasIssueWith(r.issues, "output.snt_cutoff", "imsrg-devel"));
  // Without the key the fork writer keeps its fixed thresholds (the
  // "absolute" default does not apply) and the config is valid.
  const ResolveResult ok = ResolveOutput("", "compat = \"imsrg_fork_79e9330\"");
  EXPECT_FALSE(HasIssueWith(ok.issues, "output.snt_cutoff", ""));
  EXPECT_EQ(ok.config.output.snt_cutoff, io::SntCutoff::kDevel);
  const ResolveResult dev = ResolveOutput("snt_cutoff = \"devel\"",
                                          "compat = \"imsrg_fork_79e9330\"");
  EXPECT_FALSE(HasIssueWith(dev.issues, "output.snt_cutoff", ""));
}

TEST(SntCutoff, HashesDoNotDependOnIt) {
  RunConfig base = ResolveOutput("").config;
  base.reference.nucleus = "Al27";
  base.valence.space = "sd-shell";
  RunConfig c = base;
  c.output.snt_cutoff = io::SntCutoff::kAbsolute;
  EXPECT_EQ(pipeline::FlowConfigHash(c), pipeline::FlowConfigHash(base));
  EXPECT_EQ(pipeline::PreparationHash(c), pipeline::PreparationHash(base));
}

TEST(SntCutoff, ReachesTheWriterOptions) {
  RunConfig c =
      ResolveOutput("snt_cutoff = \"absolute\"\nsnt_cutoff_threshold = 1.0e-12")
          .config;
  pipeline::OperatorFrame frame;
  frame.ms_bare = basis::ModelSpace::FromNames({.emax = 2, .lmax = 2}, 16.0,
                                               "O16", "sd-shell");
  EXPECT_EQ(pipeline::MakeValenceWriteOptions(
                c, frame, io::ValenceWriteMode::kHamiltonian)
                .cutoff,
            io::SntCutoff::kAbsolute);
  EXPECT_EQ(pipeline::MakeValenceWriteOptions(
                c, frame, io::ValenceWriteMode::kHamiltonian)
                .absolute_threshold,
            1.0e-12);
}

TEST(SntCutoff, ReachesTheTensorWriterThroughWriteTensorSnt) {
  auto write = [](const std::string& key, const std::string& tag) {
    RunConfig c = ResolveOutput(key).config;
    pipeline::OperatorFrame frame;
    frame.ms_bare = basis::ModelSpace::FromNames({.emax = 2, .lmax = 2}, 16.0,
                                                 "O16", "sd-shell");
    frame.mass_number = 16;
    op::OperatorSpec spec;
    spec.rank_J = 2;
    op::Operator O(frame.ms_bare, spec);
    const auto valence = frame.ms_bare->partition().valence();
    // A one-body element between the default threshold and 1e-9 (and no
    // other element): only the absolute mode writes a row.
    O.one_body().set_element(valence[0], valence[0], 1.0e-12);
    O.SyncToDevice();
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / ("imsrg_snt_cutoff_" + tag);
    pipeline::WriteTensorSnt(path, O, c, frame);
    std::ifstream in(path);
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return text;
  };
  const std::string def = write("", "def");
  const std::string dev = write("snt_cutoff = \"devel\"", "dev");
  const std::string hi = write("snt_cutoff_threshold = 1.0e-9", "hi");
  EXPECT_NE(def.find("0.0000000000010000"), std::string::npos);
  EXPECT_EQ(dev.find("0.0000000000010000"), std::string::npos);
  EXPECT_EQ(hi.find("0.0000000000010000"), std::string::npos);
}

}  // namespace
}  // namespace imsrg::driver
