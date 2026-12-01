// SPDX-License-Identifier: GPL-3.0-only
// Copyright 2026 The imsrg authors

// The output.snt_cutoff options reach the tensor .snt writer through
// pipeline::WriteTensorSnt (own binary: it needs the Kokkos runtime).

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <gtest/gtest.h>

#include "imsrg/basis/model_space.h"
#include "imsrg/driver/config/schema.h"
#include "imsrg/driver/pipeline/operator_frame.h"
#include "imsrg/io/snt_cutoff.h"
#include "imsrg/operator/operator.h"

namespace imsrg::driver {
namespace {

std::string WriteWith(io::SntCutoff cutoff, double threshold,
                      const std::string& tag) {
  RunConfig c;
  c.output.snt_cutoff = cutoff;
  c.output.snt_cutoff_threshold = threshold;
  pipeline::OperatorFrame frame;
  frame.ms_bare = basis::ModelSpace::FromNames({.emax = 2, .lmax = 2}, 16.0,
                                               "O16", "sd-shell");
  frame.mass_number = 16;
  op::OperatorSpec spec;
  spec.rank_J = 2;
  op::Operator O(frame.ms_bare, spec);
  const auto valence = frame.ms_bare->partition().valence();
  // A large element (so the devel relative cut applies) and one between the
  // default threshold (1e-14) and 1e-9: only the absolute mode with a small
  // enough threshold writes it.
  O.one_body().set_element(valence[0], valence[0], 1.0e-12);
  O.one_body().set_element(valence[1], valence[1], 1.0);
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
}

TEST(SntCutoffTensor, ReachesTheTensorWriterThroughWriteTensorSnt) {
  const std::string kRow = "0.0000000000010000";
  EXPECT_NE(WriteWith(io::SntCutoff::kAbsolute, 1.0e-14, "a").find(kRow),
            std::string::npos);
  EXPECT_EQ(WriteWith(io::SntCutoff::kDevel, 1.0e-14, "d").find(kRow),
            std::string::npos);
  EXPECT_EQ(WriteWith(io::SntCutoff::kAbsolute, 1.0e-9, "h").find(kRow),
            std::string::npos);
}

}  // namespace
}  // namespace imsrg::driver
