// SPDX-License-Identifier: GPL-3.0-only
// Copyright 2026 The imsrg authors

// Threshold policy of the imsrg-devel format .snt writers.
#ifndef IMSRG_IO_SNT_CUTOFF_H_
#define IMSRG_IO_SNT_CUTOFF_H_

namespace imsrg::io {

/// Which elements the imsrg-devel format `.snt` writers (`WriteTokyo`,
/// `WriteTensorTokyo`) drop.
enum class SntCutoff {
  /// imsrg-devel thresholds, bit for bit: relative cuts against the
  /// full-space operator norms (and the norm gates).
  kDevel,
  /// The devel rule, except that every element with |v| >= 1.0e-9 is kept in
  /// the one-body and the two-body part (also when a norm gate would suppress
  /// it). An element is dropped iff the devel rule drops it AND |v| < 1.0e-9,
  /// so the output is a superset of the devel output; common rows are
  /// byte-identical and in the same order. Ignored by the fork formats and
  /// by the NuShellX writers.
  kAbsolute
};

}  // namespace imsrg::io

#endif  // IMSRG_IO_SNT_CUTOFF_H_
