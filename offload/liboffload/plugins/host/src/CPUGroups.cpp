//===- CPUGroups.cpp - CPU groups of the host plugin ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CPUGroups.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>
#include <climits>

using namespace llvm;
using namespace llvm::offload::plugin::cpugroups;

static Error groupsError(const Twine &Msg) {
  return createStringError(inconvertibleErrorCode(),
                           Twine(GroupsEnvVar) + " refused: " + Msg);
}

static Error listError(const Twine &Msg) {
  return createStringError(inconvertibleErrorCode(), Msg);
}

/// Parse a non-negative decimal ID of at most MaxID. Leading '+' or '-',
/// spaces and anything after the digits are refused by the caller's token
/// split, so only digits are accepted here.
static bool parseID(StringRef S, int MaxID, int &ID) {
  if (S.empty() || S.size() > 10 || !all_of(S, isDigit))
    return false;
  unsigned long long V = 0;
  for (char C : S)
    V = V * 10 + (C - '0');
  if (V > static_cast<unsigned long long>(MaxID))
    return false;
  ID = static_cast<int>(V);
  return true;
}

Expected<std::vector<int>>
llvm::offload::plugin::cpugroups::parseCPUList(StringRef List, int MaxID) {
  if (List.empty())
    return listError("empty CPU list");
  // Collect ranges first; the bound check above keeps every range small
  // enough to expand.
  std::vector<std::pair<int, int>> Ranges;
  SmallVector<StringRef> Tokens;
  List.split(Tokens, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/true);
  for (StringRef Token : Tokens) {
    if (Token.empty())
      return listError("empty token in CPU list '" + List + "'");
    auto [First, Last] = Token.split('-');
    int Lo = -1, Hi = -1;
    bool IsRange = Token.contains('-');
    if (!parseID(First, MaxID, Lo) || (IsRange && !parseID(Last, MaxID, Hi)))
      return listError("'" + Token + "' in CPU list '" + List +
                       "' is not a CPU ID or range of possible CPUs");
    if (!IsRange)
      Hi = Lo;
    if (Hi < Lo)
      return listError("range '" + Token + "' in CPU list '" + List +
                       "' is not ascending");
    Ranges.emplace_back(Lo, Hi);
  }
  std::vector<int> CPUs;
  for (auto [Lo, Hi] : Ranges)
    for (int CPU = Lo; CPU <= Hi; ++CPU)
      CPUs.push_back(CPU);
  llvm::sort(CPUs);
  if (std::adjacent_find(CPUs.begin(), CPUs.end()) != CPUs.end())
    return listError("CPU list '" + List + "' names a CPU twice");
  return CPUs;
}

static bool isValidName(StringRef Name) {
  return !Name.empty() && Name.size() <= 32 && all_of(Name, [](char C) {
    return isAlnum(C) || C == '_' || C == '-';
  });
}

Expected<std::vector<CPUGroup>>
llvm::offload::plugin::cpugroups::parseGroups(StringRef Value,
                                              const CPUFacts &Facts) {
  if (Facts.Possible.empty())
    return groupsError("the possible CPU set is unknown");
  int MaxID = Facts.Possible.back();
  auto Contains = [](const std::vector<int> &Set, int CPU) {
    return std::binary_search(Set.begin(), Set.end(), CPU);
  };
  std::vector<int> Admitted = Facts.PlatformAdmitted;
  llvm::sort(Admitted);

  std::vector<CPUGroup> Groups;
  SmallVector<StringRef> Specs;
  Value.split(Specs, ';', /*MaxSplit=*/-1, /*KeepEmpty=*/true);
  for (StringRef Spec : Specs) {
    if (Spec.empty())
      return groupsError("empty group in '" + Value + "'");
    if (!Spec.contains(':'))
      return groupsError("group '" + Spec +
                         "' has no ':' between its name and CPU list");
    auto [NameRef, List] = Spec.split(':');
    StringRef Name = NameRef;
    if (!isValidName(Name))
      return groupsError("group name '" + Name +
                         "' must have 1 to 32 characters from A-Z a-z 0-9 "
                         "_ -");
    if (any_of(Groups, [&](const CPUGroup &G) { return G.Name == Name; }))
      return groupsError("group name '" + Name + "' is repeated");
    auto CPUsOrErr = parseCPUList(List, MaxID);
    if (!CPUsOrErr)
      return groupsError("group '" + Name +
                         "': " + toString(CPUsOrErr.takeError()));
    CPUGroup Group{Name.str(), std::move(*CPUsOrErr), {}};
    for (int CPU : Group.CPUs) {
      if (!Contains(Facts.Possible, CPU))
        return groupsError("CPU " + Twine(CPU) + " of group '" + Name +
                           "' is not a possible CPU");
      for (const CPUGroup &Other : Groups)
        if (Contains(Other.CPUs, CPU))
          return groupsError("CPU " + Twine(CPU) + " is in groups '" +
                             Other.Name + "' and '" + Name + "'");
      if (!Contains(Facts.Online, CPU))
        return groupsError("CPU " + Twine(CPU) + " of group '" + Name +
                           "' is offline");
      bool Started = Facts.StartupAllowed(CPU);
      if (!Started && !Contains(Admitted, CPU))
        return groupsError("CPU " + Twine(CPU) + " of group '" + Name +
                           "' is not in the CPU set this process started "
                           "with, and no platform admits it");
      Group.Admitted.push_back(!Started);
    }
    Groups.push_back(std::move(Group));
  }
  return Groups;
}

Expected<std::vector<int>>
llvm::offload::plugin::cpugroups::readSysCPUList(const char *Path) {
  auto BufOrErr = MemoryBuffer::getFileAsStream(Path);
  if (!BufOrErr)
    return createStringError(BufOrErr.getError(), "cannot read %s", Path);
  StringRef Text = (*BufOrErr)->getBuffer().trim();
  auto CPUsOrErr = parseCPUList(Text, INT_MAX - 1);
  if (!CPUsOrErr)
    return createStringError(inconvertibleErrorCode(), "cannot parse %s: %s",
                             Path, toString(CPUsOrErr.takeError()).c_str());
  return CPUsOrErr;
}
