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
  /// The devel rule, except that every element with |v| >= the threshold
  /// (`absolute_threshold` of the options, default 1.0e-14) is kept in the
  /// one-body and the two-body part (also when a norm gate would suppress it;
  /// the tensor writer's absolute 1e-9 two-body rule is lowered to the
  /// threshold). An element is dropped iff the devel rule drops it AND
  /// |v| < threshold, so the output is a superset of the devel output;
  /// common rows have identical text and order. Exception: if the devel file
  /// has no one-body rows but this one has some, the tensor writer's common
  /// two-body rows switch from general to fixed number format, and the scalar
  /// writer's two-body count line prints hw as `16.0000000000000000` (the
  /// values are identical). Ignored by the fork formats and by the NuShellX
  /// writers.
  kAbsolute
};

}  // namespace imsrg::io

#endif  // IMSRG_IO_SNT_CUTOFF_H_
