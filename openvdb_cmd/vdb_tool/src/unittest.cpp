// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

#define _USE_MATH_DEFINES

#include "Tool.h"
#include "Parser.h"
#include "Util.h"

#include <cstdio>// for std::remove and subprocess streams
#include <climits>
#include <string>
#include <fstream>
#include <set>
#include <thread>
#include <cmath>// for std::isinf, std::isnan
#include <chrono>
#include <filesystem>
#include <memory>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <direct.h>// for mkdir
int mkdir_wrapper(const char *dirname) { return _mkdir(dirname); }
#else
#include <cerrno>
#include <csignal>
#include <sys/stat.h>// for mkdir
#include <sys/wait.h>
#include <unistd.h>
int mkdir_wrapper(const char *dirname) { return mkdir(dirname, 0777); }
#endif

#include "gtest/gtest.h"

// The fixture for testing class.
class Test_vdb_tool : public ::testing::Test
{
protected:
    Test_vdb_tool() {}

    ~Test_vdb_tool() override {}

    // If the constructor and destructor are not enough for setting up
    // and cleaning up each test, you can define the following methods:

    void SetUp() override
    {
        if (!openvdb::vdb_tool::fileExists("data")) {
            if (mkdir_wrapper("data") == -1) {
                std::cerr << "Test_vdb_tool::SetUp: Failed to create \"data\" directory :  " << strerror(errno) << std::endl;
            } else {
                std::cerr << "Successfully created \"data\" directory\n";
            }
        }
        // Capture diagnostics written to std::clog and std::cerr, e.g. by expected
        // failures, so they are only printed if the test fails (see TearDown).
        mOldClog = std::clog.rdbuf(mCaptured.rdbuf());
        mOldCerr = std::cerr.rdbuf(mCaptured.rdbuf());
    }

    void TearDown() override
    {
        std::clog.rdbuf(mOldClog);
        std::cerr.rdbuf(mOldCerr);
        if (HasFailure() && !mCaptured.str().empty()) {
            std::cerr << "Captured std::clog/std::cerr output:\n" << mCaptured.str();
        }
    }

    std::ostringstream mCaptured;
    std::streambuf *mOldClog = nullptr, *mOldCerr = nullptr;

    // produce vector of tokenized c-strings from a single input string
    static std::vector<char*> getArgs(const std::string &line)
    {
      const auto tmp = openvdb::vdb_tool::tokenize(line, " ");
      std::vector<char*> args;
      std::transform(tmp.begin(), tmp.end(), std::back_inserter(args),
      [](const std::string &s){
        char *c = new char[s.size()+1];
        std::strcpy(c, s.c_str());
        return c;
      });
      return args;
    }

}; // Test_vdb_tool

TEST_F(Test_vdb_tool, Util)
{
    {// findMatch
      EXPECT_EQ(2, openvdb::vdb_tool::findMatch("bc", {"abc,a", "ab,c,bc"}));
      EXPECT_EQ(4, openvdb::vdb_tool::findMatch("abc", {"abd", "cba", "ab", "abc"}));
      EXPECT_EQ(1, openvdb::vdb_tool::findMatch("abc", {"abc", "abc ", "ab", "bc"}));
      EXPECT_EQ(2, openvdb::vdb_tool::findMatch("abc", {" abc", "abc", "ab", "abc"}));
      EXPECT_EQ(1, openvdb::vdb_tool::findMatch("o", {"abc,o", "abc", "ab", "abc"}));
      EXPECT_EQ(3, openvdb::vdb_tool::findMatch("j", {"abc,o", "a,b,c", "ab,k,j", "abc,d,a,w"}));
      EXPECT_EQ(4, openvdb::vdb_tool::findMatch("aa", {"abc,o", "a,b,c", "ab,k,j", "abc,d,aa,w"}));
      EXPECT_EQ(2, openvdb::vdb_tool::findMatch("aaa", {"abc,o", "a,aaa,c,aa", "ab,k,j", "abc,d,bb,w"}));
    }

    {// findAll
      auto vec = openvdb::vdb_tool::findAll("%1234%678%0123%");
      EXPECT_EQ( 4, vec.size());
      EXPECT_EQ( 0, vec[0]);
      EXPECT_EQ( 5, vec[1]);
      EXPECT_EQ( 9, vec[2]);
      EXPECT_EQ(14, vec[3]);
    }

    {// toLowerCase
      EXPECT_EQ(" abc=", openvdb::vdb_tool::toLowerCase(" AbC="));
    }

    {// toUpperCase
      EXPECT_EQ(" ABC=", openvdb::vdb_tool::toUpperCase(" AbC="));
    }

    {// contains
      EXPECT_TRUE( openvdb::vdb_tool::contains("path/base.ext", "base"));
      EXPECT_TRUE( openvdb::vdb_tool::contains("path/base.ext", "base", 5));
      EXPECT_FALSE(openvdb::vdb_tool::contains("path/base.ext", "base", 6));
      EXPECT_TRUE( openvdb::vdb_tool::contains("path/base.ext", 'b'));
      EXPECT_FALSE(openvdb::vdb_tool::contains("path/base.ext", "bbase"));
    }

    {// getFile
      EXPECT_EQ("base.ext", openvdb::vdb_tool::getFile("path/base.ext"));
      EXPECT_EQ("base.ext", openvdb::vdb_tool::getFile("/path/base.ext"));
      EXPECT_EQ("base.ext", openvdb::vdb_tool::getFile("C:\\path\\base.ext"));
      EXPECT_EQ("base", openvdb::vdb_tool::getFile("/path/base"));
      EXPECT_EQ("base.ext", openvdb::vdb_tool::getFile("base.ext"));
      EXPECT_EQ("base", openvdb::vdb_tool::getFile("base"));
    }

    {// getBase
      EXPECT_EQ("base", openvdb::vdb_tool::getBase("path/base.ext"));
      EXPECT_EQ("base", openvdb::vdb_tool::getBase("/path/base.ext"));
      EXPECT_EQ("base", openvdb::vdb_tool::getBase("C:\\path\\base.ext"));
      EXPECT_EQ("base", openvdb::vdb_tool::getBase("/path/base"));
      EXPECT_EQ("base", openvdb::vdb_tool::getBase("base.ext"));
      EXPECT_EQ("base", openvdb::vdb_tool::getBase("base"));
    }

    {// getExt
      EXPECT_EQ("ext", openvdb::vdb_tool::getExt("path/file_100.ext"));
      EXPECT_EQ("ext", openvdb::vdb_tool::getExt("path/file.100.ext"));
      EXPECT_EQ("e", openvdb::vdb_tool::getExt("path/file_100.e"));
      EXPECT_EQ("", openvdb::vdb_tool::getExt("path/file_100."));
      EXPECT_EQ("", openvdb::vdb_tool::getExt("path/file_100"));
    }

    {// replaceExt
      EXPECT_EQ("path/file_100.abc", openvdb::vdb_tool::replaceExt("path/file_100.ext", "abc"));
      EXPECT_EQ("path/file.100.abc", openvdb::vdb_tool::replaceExt("path/file.100.ext", "abc"));
      EXPECT_EQ("path/file_100.abc", openvdb::vdb_tool::replaceExt("path/file_100.e", "abc"));
      EXPECT_EQ("path/file_100.abc", openvdb::vdb_tool::replaceExt("path/file_100.", "abc"));
      EXPECT_EQ("path/file_100.abc", openvdb::vdb_tool::replaceExt("path/file_100", "abc"));
    }

    {// replacePath
      EXPECT_EQ("path/file_100.ext", openvdb::vdb_tool::replacePath("abc/file_100.ext", "path"));
      EXPECT_EQ("/path/file.100.ext", openvdb::vdb_tool::replacePath("/abc/file.100.ext", "/path"));
      EXPECT_EQ("path/file_100.ext", openvdb::vdb_tool::replacePath("foo/bar/file_100.ext", "path"));
      EXPECT_EQ("path/abc/file_100.ext", openvdb::vdb_tool::replacePath("foo/bar/file_100.ext", "path/abc"));
      EXPECT_EQ("/path/abc/file_100.ext", openvdb::vdb_tool::replacePath("/foo/bar/file_100.ext", "/path/abc"));
    }

    {// findFileExt
      EXPECT_EQ(0, openvdb::vdb_tool::findFileExt("path/file_002.eXt", {"ext", "abs", "ab"}, false));
      EXPECT_EQ(1, openvdb::vdb_tool::findFileExt("path/file_002.eXt", {"ext", "abs", "ab"}));
      EXPECT_EQ(1, openvdb::vdb_tool::findFileExt("path/file_002.EXT", {"ext", "ext", "ab"}));
      EXPECT_EQ(3, openvdb::vdb_tool::findFileExt("path/file_002.EXT", {"e",   "ex",  "ext"}));
      EXPECT_EQ(1, openvdb::vdb_tool::findFileExt("path/file_002.ext", {"ext", "ext", "ab"}));
      EXPECT_EQ(0, openvdb::vdb_tool::findFileExt("path/file_002.ext", {"abc", "efg", "ab"}));
    }

    {// startsWith
      EXPECT_TRUE(openvdb::vdb_tool::startsWith("vfxvfxvfx",  "vfx"));
      EXPECT_FALSE(openvdb::vdb_tool::startsWith("vvfxvfxvfx", "vfx"));
    }

    {// endsWith
      EXPECT_TRUE(openvdb::vdb_tool::endsWith("vfxvfxvfx",  "vfx"));
      EXPECT_TRUE(openvdb::vdb_tool::endsWith("vvfxvfxvfx", "vfx"));
      EXPECT_TRUE(openvdb::vdb_tool::endsWith("file.ext", "ext"));
    }

    {// tokenize
      auto tokens = openvdb::vdb_tool::tokenize("1 2 3-4 5   6");
      EXPECT_EQ(5, tokens.size());
      EXPECT_EQ("1",   tokens[0]);
      EXPECT_EQ("2",   tokens[1]);
      EXPECT_EQ("3-4", tokens[2]);
      EXPECT_EQ("5",   tokens[3]);
      EXPECT_EQ("6",   tokens[4]);
      tokens = openvdb::vdb_tool::tokenize("1 2 3-4 5   6", " -");
      EXPECT_EQ(6, tokens.size());
      EXPECT_EQ("1",   tokens[0]);
      EXPECT_EQ("2",   tokens[1]);
      EXPECT_EQ("3",   tokens[2]);
      EXPECT_EQ("4",   tokens[3]);
      EXPECT_EQ("5",   tokens[4]);
      EXPECT_EQ("6",   tokens[5]);
    }

    {// tokenize vectors
      auto tokens = openvdb::vdb_tool::tokenize("(1,2,3)", ",()");
      EXPECT_EQ(3,   tokens.size());
      EXPECT_EQ("1", tokens[0]);
      EXPECT_EQ("2", tokens[1]);
      EXPECT_EQ("3", tokens[2]);
      tokens = openvdb::vdb_tool::tokenize("1,2,3", ",()");
      EXPECT_EQ(3,   tokens.size());
      EXPECT_EQ("1", tokens[0]);
      EXPECT_EQ("2", tokens[1]);
      EXPECT_EQ("3", tokens[2]);
      tokens = openvdb::vdb_tool::tokenize("((1,2,3),(4,5,6))", ",()");
      EXPECT_EQ(6,   tokens.size());
      EXPECT_EQ("1", tokens[0]);
      EXPECT_EQ("2", tokens[1]);
      EXPECT_EQ("3", tokens[2]);
      EXPECT_EQ("4", tokens[3]);
      EXPECT_EQ("5", tokens[4]);
      EXPECT_EQ("6", tokens[5]);
      tokens = openvdb::vdb_tool::tokenize("[(1,2,3),(4,5,6)]", ",()[]");
      EXPECT_EQ(6,   tokens.size());
      EXPECT_EQ("1", tokens[0]);
      EXPECT_EQ("2", tokens[1]);
      EXPECT_EQ("3", tokens[2]);
      EXPECT_EQ("4", tokens[3]);
      EXPECT_EQ("5", tokens[4]);
      EXPECT_EQ("6", tokens[5]);
    }

    {// vectorize
      auto vec = openvdb::vdb_tool::vectorize<float>("[(1.1,2.3,3.4),(4.3,5.6,6.7)]", ",()[]");
      EXPECT_EQ(   6, vec.size());
      EXPECT_EQ(1.1f, vec[0]);
      EXPECT_EQ(2.3f, vec[1]);
      EXPECT_EQ(3.4f, vec[2]);
      EXPECT_EQ(4.3f, vec[3]);
      EXPECT_EQ(5.6f, vec[4]);
      EXPECT_EQ(6.7f, vec[5]);
    }

    {// trim
      EXPECT_EQ("-a-=bs-=", openvdb::vdb_tool::trim(" -a-=bs-= "));
      EXPECT_EQ("a-=bs", openvdb::vdb_tool::trim(" -a-=bs-= ", " =-"));
    }

    {// findArg
      EXPECT_NO_THROW({
        EXPECT_EQ("bar", openvdb::vdb_tool::findArg({"v=foo", "val=bar"}, "val"));
        EXPECT_EQ("", openvdb::vdb_tool::findArg({"v=foo", "val="}, "val"));
      });
      EXPECT_THROW(openvdb::vdb_tool::findArg({"v=foo", "va=bar"}, "val"), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::findArg({"v=foo", "val"}, "val"), std::invalid_argument);
    }

    {// isInt
      int i=-1;
      EXPECT_FALSE(openvdb::vdb_tool::isInt("", i));
      EXPECT_EQ(-1, i);
      EXPECT_TRUE(openvdb::vdb_tool::isInt("-5", i));
      EXPECT_EQ(-5, i);
      EXPECT_FALSE(openvdb::vdb_tool::isInt("-6.0", i));
    }

    {// strToInt
      EXPECT_NO_THROW({
        EXPECT_EQ( 1, openvdb::vdb_tool::strToInt("1"));
        EXPECT_EQ(-5, openvdb::vdb_tool::strToInt("-5"));
      });
      EXPECT_THROW(openvdb::vdb_tool::strToInt("1.0"), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strToInt("1 "),  std::invalid_argument);
    }

    {// isFloat
      float v=-1.0f;
      EXPECT_FALSE(openvdb::vdb_tool::isFloat("", v));
      EXPECT_EQ(-1.0f, v);
      EXPECT_TRUE(openvdb::vdb_tool::isFloat("-5", v));
      EXPECT_EQ(-5.0f, v);
      EXPECT_TRUE(openvdb::vdb_tool::isFloat("-6.0", v));
      EXPECT_EQ(-6.0, v);
      EXPECT_FALSE(openvdb::vdb_tool::isFloat("-7.0f", v));
    }

    {// strToFloat
      EXPECT_NO_THROW({
        EXPECT_EQ(0.02f, openvdb::vdb_tool::strToFloat("0.02"));
        EXPECT_EQ( 1.0f, openvdb::vdb_tool::strToFloat("1"));
        EXPECT_EQ(-5.0f, openvdb::vdb_tool::strToFloat("-5.0"));
      });
      EXPECT_THROW(openvdb::vdb_tool::strToFloat(""), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strToFloat("1.0f"), std::invalid_argument);
    }

    {// strToDouble
      EXPECT_NO_THROW({
        EXPECT_EQ(0.02, openvdb::vdb_tool::strToDouble("0.02"));
        EXPECT_EQ( 1.0, openvdb::vdb_tool::strToDouble("1"));
        EXPECT_EQ(-5.0, openvdb::vdb_tool::strToDouble("-5.0"));
      });
      EXPECT_THROW(openvdb::vdb_tool::strToDouble(""), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strToDouble("1.0f"), std::invalid_argument);
    }

    {// strToBool
      EXPECT_NO_THROW({
        EXPECT_TRUE(openvdb::vdb_tool::strToBool("1"));
        EXPECT_TRUE(openvdb::vdb_tool::strToBool("true"));
        EXPECT_TRUE(openvdb::vdb_tool::strToBool("TRUE"));
        EXPECT_TRUE(openvdb::vdb_tool::strToBool("TrUe"));
        EXPECT_FALSE(openvdb::vdb_tool::strToBool("0"));
        EXPECT_FALSE(openvdb::vdb_tool::strToBool("false"));
        EXPECT_FALSE(openvdb::vdb_tool::strToBool("FALSE"));
        EXPECT_FALSE(openvdb::vdb_tool::strToBool("FaLsE"));
      });
      EXPECT_THROW(openvdb::vdb_tool::strToBool(""), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strToBool("2"), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strToBool("t"), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strToBool("f"), std::invalid_argument);
    }

    {// strSizeToByteSize
      EXPECT_NO_THROW({
        EXPECT_EQ(uint64_t(2), openvdb::vdb_tool::strSizeToByteSize("2"));
        EXPECT_EQ(uint64_t(2), openvdb::vdb_tool::strSizeToByteSize("2B"));
        EXPECT_EQ(uint64_t(2048), openvdb::vdb_tool::strSizeToByteSize("2KB"));
        EXPECT_EQ(uint64_t(40) << 20, openvdb::vdb_tool::strSizeToByteSize("40MB"));
        EXPECT_EQ(uint64_t(21) << 30, openvdb::vdb_tool::strSizeToByteSize("21GB"));
        EXPECT_EQ(uint64_t(12) << 40, openvdb::vdb_tool::strSizeToByteSize("12TB"));
        EXPECT_EQ(uint64_t(2), openvdb::vdb_tool::strSizeToByteSize(" 2  "));
        EXPECT_EQ(uint64_t(2), openvdb::vdb_tool::strSizeToByteSize(" 2B  "));
        EXPECT_EQ(uint64_t(2048), openvdb::vdb_tool::strSizeToByteSize(" 2KB  "));
        EXPECT_EQ(uint64_t(40) << 20, openvdb::vdb_tool::strSizeToByteSize(" 40MB  "));
        EXPECT_EQ(uint64_t(21) << 30, openvdb::vdb_tool::strSizeToByteSize(" 21GB  "));
        EXPECT_EQ(uint64_t(12) << 40, openvdb::vdb_tool::strSizeToByteSize(" 12TB  "));
      });
      EXPECT_THROW(openvdb::vdb_tool::strSizeToByteSize(""), std::out_of_range);// stoi
      EXPECT_THROW(openvdb::vdb_tool::strSizeToByteSize("2b"), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strSizeToByteSize("foo"), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strSizeToByteSize("1PB"), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strSizeToByteSize(" B"), std::invalid_argument);
      EXPECT_THROW(openvdb::vdb_tool::strSizeToByteSize("KB1KB"), std::invalid_argument);
    }

    {// isNumber
      int i=0;
      float v=0;
      EXPECT_FALSE(openvdb::vdb_tool::isNumber("", i, v));
      EXPECT_EQ(0, i);
      EXPECT_EQ(1, openvdb::vdb_tool::isNumber("-5",i,  v));
      EXPECT_EQ(-5, i);
      EXPECT_EQ(2, openvdb::vdb_tool::isNumber("-6.0", i, v));
      EXPECT_EQ(-6.0, v);
      EXPECT_FALSE(openvdb::vdb_tool::isNumber("-7.0f", i, v));
    }

    {// uuid: uniqueness across many calls
      std::set<std::string> tmp;
      const size_t size = 10000;
      for (size_t i=0; i<size; ++i) {
        EXPECT_TRUE(tmp.emplace(openvdb::vdb_tool::uuid()).second);
      }
      EXPECT_EQ(size, tmp.size());
    }

    {// uuid: RFC 4122 v4 format conformance
      // "xxxxxxxx-xxxx-4xxx-Nxxx-xxxxxxxxxxxx" — 36 chars, hyphens at fixed
      // positions, version nibble (pos 14) = '4', variant nibble (pos 19) in
      // {8,9,a,b}, every other char a lowercase hex digit.
      auto isHex = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
      };
      for (int i = 0; i < 1000; ++i) {
        const std::string id = openvdb::vdb_tool::uuid();
        ASSERT_EQ(36u, id.size()) << "got: " << id;
        EXPECT_EQ('-', id[8])  << id;
        EXPECT_EQ('-', id[13]) << id;
        EXPECT_EQ('-', id[18]) << id;
        EXPECT_EQ('-', id[23]) << id;
        EXPECT_EQ('4', id[14]) << "version nibble must be 4: " << id;
        const char v = id[19];
        EXPECT_TRUE(v == '8' || v == '9' || v == 'a' || v == 'b')
            << "variant nibble must be 8/9/a/b: " << id;
        for (size_t k = 0; k < id.size(); ++k) {
          if (k == 8 || k == 13 || k == 18 || k == 23) continue;
          EXPECT_TRUE(isHex(id[k]))
              << "non-hex char at index " << k << " in " << id;
        }
      }
    }

    {// uuid: thread-safety — no two threads produce the same UUID and no
     // generated string is malformed under concurrent access. Catches
     // regressions if the thread_local PRNG is ever changed back to a
     // process-wide static.
      constexpr int kThreads = 8;
      constexpr int kPerThread = 2000;
      std::vector<std::vector<std::string>> perThread(kThreads);
      std::vector<std::thread> workers;
      workers.reserve(kThreads);
      for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
          perThread[t].reserve(kPerThread);
          for (int i = 0; i < kPerThread; ++i) {
            perThread[t].push_back(openvdb::vdb_tool::uuid());
          }
        });
      }
      for (auto& w : workers) w.join();
      std::set<std::string> all;
      for (const auto& bucket : perThread) {
        for (const auto& id : bucket) {
          EXPECT_EQ(36u, id.size()) << id;
          EXPECT_TRUE(all.insert(id).second) << "duplicate across threads: " << id;
        }
      }
      EXPECT_EQ(static_cast<size_t>(kThreads * kPerThread), all.size());
    }

    {//swapBytes
      const int i = 4, j = openvdb::vdb_tool::swapBytes(i);
      EXPECT_NE(i, j);
      EXPECT_EQ(i, openvdb::vdb_tool::swapBytes(j));

      const float a = 4, b = openvdb::vdb_tool::swapBytes(a);
      EXPECT_NE(a, b);
      EXPECT_EQ(a, openvdb::vdb_tool::swapBytes(b));

      const double x = 4, y = openvdb::vdb_tool::swapBytes(x);
      EXPECT_NE(x, y);
      EXPECT_EQ(x, openvdb::vdb_tool::swapBytes(y));

      int vec_i[3]={3,4,5}, vec_j[3];
      for (int n=0; n<3; ++n) {
        vec_j[n] = openvdb::vdb_tool::swapBytes(vec_i[n]);
        EXPECT_NE(vec_i[n], vec_j[n]);
      }
      openvdb::vdb_tool::swapBytes(vec_j, 3);
      for (int n=0; n<3; ++n) EXPECT_EQ(vec_i[n], vec_j[n]);

      float vec_a[3]={3,4,5}, vec_b[3];
      for (int n=0; n<3; ++n) {
        vec_b[n] = openvdb::vdb_tool::swapBytes(vec_a[n]);
        EXPECT_NE(vec_a[n], vec_b[n]);
      }
      openvdb::vdb_tool::swapBytes(vec_b, 3);
      for (int n=0; n<3; ++n) EXPECT_EQ(vec_a[n], vec_b[n]);

      double vec_x[3]={3,4,5}, vec_y[3];
      for (int n=0; n<3; ++n) {
        vec_y[n] = openvdb::vdb_tool::swapBytes(vec_x[n]);
        EXPECT_NE(vec_x[n], vec_y[n]);
      }
      openvdb::vdb_tool::swapBytes(vec_y, 3);
      for (int n=0; n<3; ++n) EXPECT_EQ(vec_x[n], vec_y[n]);
    }
    {// weird pointer behaviour
      float vec[4], *p = vec;
      EXPECT_EQ(vec, p);// of course
      EXPECT_EQ((char*)(vec),  (char*)p);// sure
      EXPECT_EQ((char*)(&vec), (char*)p);// wait, what?!
      EXPECT_NE((char*)(vec),  (char*)(&p));// yep
      EXPECT_NE((char*)(&p),   (char*)p);// of course
    }

    {// fileExists
      using namespace openvdb::vdb_tool;
      EXPECT_TRUE(fileExists("data"));// directory created by SetUp
      EXPECT_FALSE(fileExists("data/no_such_file_xyz_42.bin"));
      const std::string probe = "data/fileExists_probe.tmp";
      { std::ofstream os(probe); os << "x"; }
      EXPECT_TRUE(fileExists(probe));
      std::remove(probe.c_str());
      EXPECT_FALSE(fileExists(probe));
    }

    {// getPath
      using namespace openvdb::vdb_tool;
      EXPECT_EQ("path",     getPath("path/base.ext"));
      EXPECT_EQ("/path",    getPath("/path/base.ext"));
      // Backslash separators in the INPUT are accepted (normalized to '/'
      // before parsing) but the OUTPUT uses the canonical '/' separator
      // because std::filesystem on POSIX does not emit '\\'.
      EXPECT_EQ("C:/path",  getPath("C:\\path\\base.ext"));
      EXPECT_EQ("path/sub", getPath("path/sub/base.ext"));
      EXPECT_EQ(".",        getPath("base.ext"));// no separator → "."
      EXPECT_EQ(".",        getPath("base"));
      EXPECT_EQ(".",        getPath(""));        // empty → "."
      EXPECT_EQ("/",        getPath("/file"));   // root: keep separator
      EXPECT_EQ("/",        getPath("/"));
      EXPECT_EQ("/",        getPath("\\file"));  // backslash normalized to '/'
    }

    {// getName
      using namespace openvdb::vdb_tool;
      EXPECT_EQ("base",     getName("path/base.ext"));
      EXPECT_EQ("base",     getName("/path/base.ext"));
      EXPECT_EQ("base",     getName("C:\\path\\base.ext"));
      EXPECT_EQ("base",     getName("base.ext"));
      EXPECT_EQ("base0123", getName("path/base0123.ext"));
      EXPECT_EQ("base0123", getName("base0123.ext"));
    }

    {// getNumber
      using namespace openvdb::vdb_tool;
      EXPECT_EQ("0123", getNumber("path/base0123.ext"));
      EXPECT_EQ("100",  getNumber("base_100.ext"));
      EXPECT_EQ("0042", getNumber("file_0042.txt"));
    }

    {// in-place toLowerCase / toUpperCase return a reference to the input
      using namespace openvdb::vdb_tool;
      std::string s = "Hello World";
      std::string &refL = toLowerCase(s);
      EXPECT_EQ(&s, &refL);                  // same object
      EXPECT_EQ("hello world", s);
      std::string &refU = toUpperCase(s);
      EXPECT_EQ(&s, &refU);
      EXPECT_EQ("HELLO WORLD", s);
    }

    {// isInt(float)
      using namespace openvdb::vdb_tool;
      EXPECT_TRUE (isInt( 0.0f));
      EXPECT_TRUE (isInt( 1.0f));
      EXPECT_TRUE (isInt(-2.0f));
      EXPECT_FALSE(isInt( 1.5f));
      EXPECT_FALSE(isInt(-0.25f));
    }

    {// strTo<T> dispatcher with explicit template argument
      using namespace openvdb::vdb_tool;
      EXPECT_EQ(42,    strTo<int>("42"));
      EXPECT_EQ(3.14f, strTo<float>("3.14"));
      EXPECT_EQ(3.14,  strTo<double>("3.14"));
      EXPECT_TRUE (strTo<bool>("true"));
      EXPECT_TRUE (strTo<bool>("1"));
      EXPECT_FALSE(strTo<bool>("false"));
      EXPECT_FALSE(strTo<bool>("0"));
      EXPECT_THROW(strTo<int>("nope"),   std::invalid_argument);
      EXPECT_THROW(strTo<float>(""),     std::invalid_argument);
      EXPECT_THROW(strTo<double>("xyz"), std::invalid_argument);
      EXPECT_THROW(strTo<bool>(""),      std::invalid_argument);
    }

    {// vectorize<int>
      using namespace openvdb::vdb_tool;
      auto v = vectorize<int>("1 2 3 -4");
      ASSERT_EQ(4u, v.size());
      EXPECT_EQ( 1, v[0]);
      EXPECT_EQ( 2, v[1]);
      EXPECT_EQ( 3, v[2]);
      EXPECT_EQ(-4, v[3]);
      v = vectorize<int>("1,2,3", " ,");
      ASSERT_EQ(3u, v.size());
      EXPECT_EQ(1, v[0]);
      EXPECT_THROW(vectorize<int>("1 foo 3"), std::invalid_argument);
    }

    {// vectorize<bool>
      using namespace openvdb::vdb_tool;
      auto v = vectorize<bool>("1 0 true false");
      ASSERT_EQ(4u, v.size());
      EXPECT_TRUE (v[0]);
      EXPECT_FALSE(v[1]);
      EXPECT_TRUE (v[2]);
      EXPECT_FALSE(v[3]);
      EXPECT_THROW(vectorize<bool>("1 maybe 0"), std::invalid_argument);
    }

    {// vectorize<std::string>
      using namespace openvdb::vdb_tool;
      auto v = vectorize<std::string>("foo bar baz");
      ASSERT_EQ(3u, v.size());
      EXPECT_EQ("foo", v[0]);
      EXPECT_EQ("bar", v[1]);
      EXPECT_EQ("baz", v[2]);
    }

    {// findIntN: "option=1,3,6" -> {1,3,6}
      using namespace openvdb::vdb_tool;
      auto v = findIntN({"cmd", "rgb=1,3,6"}, "rgb");
      ASSERT_EQ(3u, v.size());
      EXPECT_EQ(1, v[0]);
      EXPECT_EQ(3, v[1]);
      EXPECT_EQ(6, v[2]);
      // space-separated values are also accepted (delimiter set is " ,")
      v = findIntN({"opt=1 2 3"}, "opt");
      ASSERT_EQ(3u, v.size());
      EXPECT_EQ(1, v[0]);
      EXPECT_EQ(2, v[1]);
      EXPECT_EQ(3, v[2]);
      EXPECT_THROW(findIntN({"opt=1,foo,3"}, "opt"), std::invalid_argument);
      EXPECT_THROW(findIntN({"abc=1"}, "missing"),   std::invalid_argument);
    }

    {// findFltN: "option=1.3,-3.1,6.0" -> {1.3f,-3.1f,6.0f}
      using namespace openvdb::vdb_tool;
      auto v = findFltN({"opt=1.3,-3.1,6.0"}, "opt");
      ASSERT_EQ(3u, v.size());
      EXPECT_FLOAT_EQ( 1.3f, v[0]);
      EXPECT_FLOAT_EQ(-3.1f, v[1]);
      EXPECT_FLOAT_EQ( 6.0f, v[2]);
      EXPECT_THROW(findFltN({"opt=1.0,bad"}, "opt"), std::invalid_argument);
      EXPECT_THROW(findFltN({"abc=1.0"}, "missing"), std::invalid_argument);
    }

    {// isLittleEndian: deterministic and cross-checks a byte-inspected uint16_t
      using namespace openvdb::vdb_tool;
      const bool le = isLittleEndian();
      EXPECT_EQ(le, isLittleEndian());// idempotent
      const uint16_t v = 0x0102;
      const bool actuallyLittle = (*reinterpret_cast<const uint8_t*>(&v) == 0x02);
      EXPECT_EQ(actuallyLittle, le);
    }

    {// dateStamp: format "YYYY-MM-DD_HH-MM-SS" (19 chars)
      using namespace openvdb::vdb_tool;
      const std::string s = dateStamp();
      ASSERT_EQ(19u, s.size());
      EXPECT_EQ('-', s[4]);
      EXPECT_EQ('-', s[7]);
      EXPECT_EQ('_', s[10]);
      EXPECT_EQ('-', s[13]);
      EXPECT_EQ('-', s[16]);
      for (size_t i : {0u,1u,2u,3u,5u,6u,8u,9u,11u,12u,14u,15u,17u,18u}) {
        EXPECT_TRUE(std::isdigit(static_cast<unsigned char>(s[i]))) << "char " << i << " = " << s[i];
      }
    }

    {// Spinner: glyph cycles through |/-\ then wraps to |
      using namespace openvdb::vdb_tool;
      std::stringstream ss;
      Spinner spin(ss);
      spin("step1");
      spin("step2");
      spin("step3");
      spin("step4");
      spin("step5");// expected to wrap back to '|'
      const std::string out = ss.str();
      EXPECT_NE(std::string::npos, out.find("step1: |"));
      EXPECT_NE(std::string::npos, out.find("step2: /"));
      EXPECT_NE(std::string::npos, out.find("step3: -"));
      EXPECT_NE(std::string::npos, out.find("step4: \\"));
      EXPECT_NE(std::string::npos, out.find("step5: |"));// wrapped
    }

    {// tokenize edge cases not covered above
      using namespace openvdb::vdb_tool;
      EXPECT_TRUE(tokenize("").empty());          // empty input
      EXPECT_TRUE(tokenize("   ").empty());       // only delimiters
      auto t = tokenize("a  b   c", " ");         // consecutive delimiters → tokens skipped
      ASSERT_EQ(3u, t.size());
      EXPECT_EQ("a", t[0]);
      EXPECT_EQ("b", t[1]);
      EXPECT_EQ("c", t[2]);
    }

    {// startsWith / endsWith edge cases
      using namespace openvdb::vdb_tool;
      EXPECT_TRUE (startsWith("anything", ""));// empty pattern is always a prefix
      EXPECT_TRUE (endsWith  ("anything", ""));// empty pattern is always a suffix
      EXPECT_FALSE(startsWith("ab", "abc"));   // pattern longer than string
      EXPECT_FALSE(endsWith  ("ab", "abc"));
      EXPECT_TRUE (startsWith("abc", "abc"));  // equal
      EXPECT_TRUE (endsWith  ("abc", "abc"));
    }
}// Util

TEST_F(Test_vdb_tool, getArgs)
{
  const std::vector<char*> args = getArgs("cmd -action option=1.0");
  EXPECT_EQ(3, args.size());
  EXPECT_EQ(0, strcmp("cmd", args[0]));
  EXPECT_EQ(0, strcmp("-action", args[1]));
  EXPECT_EQ(0, strcmp("option=1.0", args[2]));
}

TEST_F(Test_vdb_tool, Geometry)
{
  openvdb::vdb_tool::Geometry geo;
  {// test empty
    EXPECT_TRUE(geo.isEmpty());
    EXPECT_FALSE(geo.isPoints());
    EXPECT_FALSE(geo.isMesh());
  }
  {// test non-empty
    geo.setName("test");
    geo.vtx().emplace_back(1.0f, 2.0f, 3.0f);
    geo.vtx().emplace_back(4.0f, 5.0f, 6.0f);
    geo.vtx().emplace_back(7.0f, 8.0f, 9.0f);
    geo.vtx().emplace_back(10.0f, 11.0f, 12.0f);
    geo.tri().emplace_back(0,1,2);
    geo.tri().emplace_back(1,2,3);
    geo.quad().emplace_back(0,1,2,3);
    EXPECT_FALSE(geo.isEmpty());
    EXPECT_FALSE(geo.isPoints());
    EXPECT_TRUE(geo.isMesh());
    EXPECT_EQ(4, geo.vtxCount());
    EXPECT_EQ(2, geo.triCount());
    EXPECT_EQ(1, geo.quadCount());

    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo.bbox().min());
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo.bbox().max());

    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo.vtx()[0]);
    EXPECT_EQ(openvdb::Vec3f(4,5,6), geo.vtx()[1]);
    EXPECT_EQ(openvdb::Vec3f(7,8,9), geo.vtx()[2]);
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo.vtx()[3]);

    EXPECT_EQ(openvdb::Vec3I(0,1,2), geo.tri()[0]);
    EXPECT_EQ(openvdb::Vec3I(1,2,3), geo.tri()[1]);

    EXPECT_EQ(openvdb::Vec4I(0,1,2,3), geo.quad()[0]);
  }
  {// Geometry::Header
    openvdb::vdb_tool::Geometry::Header header(geo);
    EXPECT_EQ(4, header.name);
    EXPECT_EQ(4, header.vtx);
    EXPECT_EQ(2, header.tri);
    EXPECT_EQ(1, header.quad);
  }
  std::string buffer;
  {// test streaming to buffer
    std::ostringstream os(std::ios_base::binary);
    const size_t size = geo.writeGEO(os);
    EXPECT_TRUE(size>0);
    buffer = os.str();
    EXPECT_EQ(size, buffer.size());
  }
  {// test streaming from buffer
    std::istringstream is(buffer, std::ios_base::binary);
    openvdb::vdb_tool::Geometry geo2;
    EXPECT_EQ(buffer.size(), geo2.readGEO(is));
    EXPECT_EQ(4, geo2.vtxCount());
    EXPECT_EQ(2, geo2.triCount());
    EXPECT_EQ(1, geo2.quadCount());
    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo2.bbox().min());
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo2.bbox().max());

    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo2.vtx()[0]);
    EXPECT_EQ(openvdb::Vec3f(4,5,6), geo2.vtx()[1]);
    EXPECT_EQ(openvdb::Vec3f(7,8,9), geo2.vtx()[2]);
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo2.vtx()[3]);

    EXPECT_EQ(openvdb::Vec3I(0,1,2), geo2.tri()[0]);
    EXPECT_EQ(openvdb::Vec3I(1,2,3), geo2.tri()[1]);

    EXPECT_EQ(openvdb::Vec4I(0,1,2,3), geo2.quad()[0]);
  }
  {// write to file
    std::ofstream os("data/test.geo", std::ios_base::binary);
    EXPECT_TRUE(geo.writeGEO(os));
  }
  {// read from file
    std::ifstream is("data/test.geo", std::ios_base::binary);
    openvdb::vdb_tool::Geometry geo2;
    EXPECT_TRUE(geo2.readGEO(is));
    EXPECT_EQ(4, geo2.vtxCount());
    EXPECT_EQ(2, geo2.triCount());
    EXPECT_EQ(1, geo2.quadCount());
    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo2.bbox().min());
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo2.bbox().max());

    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo2.vtx()[0]);
    EXPECT_EQ(openvdb::Vec3f(4,5,6), geo2.vtx()[1]);
    EXPECT_EQ(openvdb::Vec3f(7,8,9), geo2.vtx()[2]);
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo2.vtx()[3]);

    EXPECT_EQ(openvdb::Vec3I(0,1,2), geo2.tri()[0]);
    EXPECT_EQ(openvdb::Vec3I(1,2,3), geo2.tri()[1]);

    EXPECT_EQ(openvdb::Vec4I(0,1,2,3), geo2.quad()[0]);
  }
  {// test readOFF and writeOFF
    geo.write("data/test.off");
    openvdb::vdb_tool::Geometry geo2;
    geo2.read("data/test.off");
    EXPECT_EQ(4, geo2.vtxCount());
    EXPECT_EQ(2, geo2.triCount());
    EXPECT_EQ(1, geo2.quadCount());
    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo2.bbox().min());
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo2.bbox().max());

    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo2.vtx()[0]);
    EXPECT_EQ(openvdb::Vec3f(4,5,6), geo2.vtx()[1]);
    EXPECT_EQ(openvdb::Vec3f(7,8,9), geo2.vtx()[2]);
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo2.vtx()[3]);

    EXPECT_EQ(openvdb::Vec3I(0,1,2), geo2.tri()[0]);
    EXPECT_EQ(openvdb::Vec3I(1,2,3), geo2.tri()[1]);

    EXPECT_EQ(openvdb::Vec4I(0,1,2,3), geo2.quad()[0]);
  }
  #ifdef VDB_TOOL_USE_PDAL
  {// read from PDAL-supported ASCII format file
   // (NOTE: PDAL also supports other formats e.g. LAS, LAZ, E57, Draco, FBX, NumPy, OBJ,…)

   // write a test file
    std::ofstream os("data/test.txt");
    os << "X,Y,Z\n";
    for (size_t i=0; i<geo.vtxCount(); ++i) {
      os << geo.vtx()[i][0] << "," << geo.vtx()[i][1] << "," << geo.vtx()[i][2] << "\n";
    }
    os.close();

    // read the test file
    openvdb::vdb_tool::Geometry geo2;
    geo2.read("data/test.txt");
    EXPECT_EQ(4, geo2.vtxCount());

    EXPECT_EQ(openvdb::Vec3f(1,2,3), geo2.vtx()[0]);
    EXPECT_EQ(openvdb::Vec3f(4,5,6), geo2.vtx()[1]);
    EXPECT_EQ(openvdb::Vec3f(7,8,9), geo2.vtx()[2]);
    EXPECT_EQ(openvdb::Vec3f(10,11,12), geo2.vtx()[3]);
  }
  #endif

  {// PLY round-trip (binary)
    geo.write("data/test.ply");// binary by default
    openvdb::vdb_tool::Geometry geo2;
    geo2.read("data/test.ply");
    EXPECT_EQ(geo.vtxCount(),  geo2.vtxCount());
    EXPECT_EQ(geo.triCount(),  geo2.triCount());
    EXPECT_EQ(geo.quadCount(), geo2.quadCount());
    for (size_t i = 0; i < geo.vtxCount(); ++i) EXPECT_EQ(geo.vtx()[i], geo2.vtx()[i]);
    for (size_t i = 0; i < geo.triCount(); ++i) EXPECT_EQ(geo.tri()[i], geo2.tri()[i]);
    for (size_t i = 0; i < geo.quadCount(); ++i) EXPECT_EQ(geo.quad()[i], geo2.quad()[i]);
  }

  {// PLY round-trip (ASCII)
    geo.write("data/test_ascii.ply", /*ascii=*/true);
    openvdb::vdb_tool::Geometry geo2;
    geo2.read("data/test_ascii.ply");
    EXPECT_EQ(geo.vtxCount(),  geo2.vtxCount());
    EXPECT_EQ(geo.triCount(),  geo2.triCount());
    EXPECT_EQ(geo.quadCount(), geo2.quadCount());
    for (size_t i = 0; i < geo.vtxCount(); ++i) EXPECT_EQ(geo.vtx()[i], geo2.vtx()[i]);
    for (size_t i = 0; i < geo.triCount(); ++i) EXPECT_EQ(geo.tri()[i], geo2.tri()[i]);
    for (size_t i = 0; i < geo.quadCount(); ++i) EXPECT_EQ(geo.quad()[i], geo2.quad()[i]);
  }

  {// OBJ round-trip
    geo.write("data/test.obj");
    openvdb::vdb_tool::Geometry geo2;
    geo2.read("data/test.obj");
    EXPECT_EQ(geo.vtxCount(),  geo2.vtxCount());
    EXPECT_EQ(geo.triCount(),  geo2.triCount());
    EXPECT_EQ(geo.quadCount(), geo2.quadCount());
    for (size_t i = 0; i < geo.vtxCount(); ++i) EXPECT_EQ(geo.vtx()[i], geo2.vtx()[i]);
  }

  {// STL: writing a mesh containing quads must throw (documented in Geometry.h)
    EXPECT_THROW(geo.writeSTL("data/test_quads.stl"), std::invalid_argument);
  }

  {// STL round-trip after triangulating quads.
   // Note: STL stores per-triangle vertex coordinates rather than vertex indices,
   //       so the round-tripped Geometry's vertex *count* differs from the source.
   //       The triangle count is the invariant we can check.
    openvdb::vdb_tool::Geometry tris;
    tris.vtx()  = geo.vtx();
    tris.tri()  = geo.tri();
    tris.quad() = geo.quad();
    const size_t added = tris.triangulateQuads();
    EXPECT_EQ(0,                       tris.quadCount());
    EXPECT_EQ(geo.triCount() + added,  tris.triCount());
    EXPECT_NO_THROW(tris.write("data/test.stl"));
    openvdb::vdb_tool::Geometry stl;
    EXPECT_NO_THROW(stl.read("data/test.stl"));
    EXPECT_EQ(tris.triCount(), stl.triCount());
    EXPECT_EQ(0,               stl.quadCount());
  }

  {// XYZ read (Geometry has no XYZ writer, so build the file directly)
    {
      std::ofstream os("data/test.xyz");
      for (size_t i = 0; i < geo.vtxCount(); ++i) {
        os << geo.vtx()[i][0] << " " << geo.vtx()[i][1] << " " << geo.vtx()[i][2] << "\n";
      }
    }
    openvdb::vdb_tool::Geometry pts;
    pts.read("data/test.xyz");
    EXPECT_EQ(geo.vtxCount(), pts.vtxCount());
    EXPECT_EQ(0,              pts.triCount());
    EXPECT_EQ(0,              pts.quadCount());
    EXPECT_TRUE(pts.isPoints());
    for (size_t i = 0; i < geo.vtxCount(); ++i) EXPECT_EQ(geo.vtx()[i], pts.vtx()[i]);
  }

  {// triangulateQuads
    openvdb::vdb_tool::Geometry tmp;
    tmp.vtx()  = geo.vtx();
    tmp.tri()  = geo.tri();
    tmp.quad() = geo.quad();
    const size_t origQuad = tmp.quadCount();
    const size_t origTri  = tmp.triCount();
    const size_t origVtx  = tmp.vtxCount();
    const size_t added    = tmp.triangulateQuads();
    EXPECT_EQ(2 * origQuad,                added);  // two triangles per quad
    EXPECT_EQ(0,                           tmp.quadCount());
    EXPECT_EQ(origTri + 2 * origQuad,      tmp.triCount());
    EXPECT_EQ(origVtx,                     tmp.vtxCount()); // vertex list unchanged
    // Re-triangulating a quad-free mesh is a no-op.
    EXPECT_EQ(0, tmp.triangulateQuads());
  }

  {// triangulate (static, planar convex N-gon)
    using openvdb::vdb_tool::Geometry;
    // Triangle: 3 vertices -> 1 triangle
    auto t3 = Geometry::triangulate({0, 1, 2});
    EXPECT_EQ(1u, t3.size());
    EXPECT_EQ(openvdb::Vec3I(0,1,2), t3[0]);
    // Quad: 4 vertices -> 2 triangles (fan from vertex 0)
    auto t4 = Geometry::triangulate({0, 1, 2, 3});
    EXPECT_EQ(2u, t4.size());
    EXPECT_EQ(openvdb::Vec3I(0,1,2), t4[0]);
    EXPECT_EQ(openvdb::Vec3I(0,2,3), t4[1]);
    // Pentagon: 5 vertices -> 3 triangles
    auto t5 = Geometry::triangulate({0, 1, 2, 3, 4});
    EXPECT_EQ(3u, t5.size());
    EXPECT_EQ(openvdb::Vec3I(0,1,2), t5[0]);
    EXPECT_EQ(openvdb::Vec3I(0,2,3), t5[1]);
    EXPECT_EQ(openvdb::Vec3I(0,3,4), t5[2]);
    // Degenerate inputs return an empty triangulation.
    EXPECT_TRUE(Geometry::triangulate({}).empty());
    EXPECT_TRUE(Geometry::triangulate({0}).empty());
    EXPECT_TRUE(Geometry::triangulate({0, 1}).empty());
  }

  {// transform: uniform scale via createLinearTransform(2.0) should double every coordinate.
    openvdb::vdb_tool::Geometry tmp;
    tmp.vtx() = geo.vtx();
    auto xform = openvdb::math::Transform::createLinearTransform(2.0);
    tmp.transform(*xform);
    EXPECT_EQ(geo.vtxCount(), tmp.vtxCount());
    for (size_t i = 0; i < geo.vtxCount(); ++i) {
      EXPECT_EQ(geo.vtx()[i] * 2.0f, tmp.vtx()[i]);
    }
  }

  {// deepCopy: copy must be independent of the source.
    auto copy = geo.deepCopy();
    ASSERT_TRUE(copy != nullptr);
    EXPECT_EQ(geo.vtxCount(),  copy->vtxCount());
    EXPECT_EQ(geo.triCount(),  copy->triCount());
    EXPECT_EQ(geo.quadCount(), copy->quadCount());
    EXPECT_EQ(geo.getName(),   copy->getName());
    for (size_t i = 0; i < geo.vtxCount(); ++i) EXPECT_EQ(geo.vtx()[i], copy->vtx()[i]);
    // Mutating the copy must not affect the source.
    copy->vtx().emplace_back(99.0f, 99.0f, 99.0f);
    EXPECT_EQ(geo.vtxCount() + 1, copy->vtxCount());
    EXPECT_EQ(4u,                 geo.vtxCount());
  }
}// Geometry

TEST_F(Test_vdb_tool, GeometrySTLAsciiWhitespace)
{
    using namespace openvdb::vdb_tool;
    const std::string fileName = "data/test_ascii_whitespace.stl";
    const std::vector<openvdb::Vec3f> vertices = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0},
        {1, 0, 0}, {1, 1, 0}, {0, 1, 0}
    };
    for (const std::string indent : {"  ", "\t", " \t"}) {
        for (const std::string newline : {"\n", "\r\n"}) {
            SCOPED_TRACE(::testing::Message() << "indent=" << indent << " newline=" << newline);
            {
                // Use binary mode to preserve the chosen line endings on every platform.
                std::ofstream os(fileName, std::ios::binary);
                ASSERT_TRUE(os.is_open());
                os << "solid whitespace_test" << newline << std::scientific;
                for (size_t i = 0; i < vertices.size(); i += 3) {
                    os << indent << "facet normal 0 0 1" << newline
                       << indent << indent << "outer loop" << newline;
                    for (size_t j = 0; j < 3; ++j) {
                        const auto& p = vertices[i + j];
                        os << indent << indent << indent << "vertex "
                           << p[0] << ' ' << p[1] << ' ' << p[2] << newline;
                    }
                    os << indent << indent << "endloop" << newline
                       << indent << "endfacet" << newline;
                }
                os << "endsolid whitespace_test" << newline;
            }
            Geometry geo;
            ASSERT_NO_THROW(geo.read(fileName));
            ASSERT_EQ(vertices.size(), geo.vtxCount());
            ASSERT_EQ(2u, geo.triCount());
            EXPECT_EQ(0u, geo.quadCount());
            for (size_t i = 0; i < vertices.size(); ++i) {
                EXPECT_EQ(vertices[i], geo.vtx()[i]);
            }
            EXPECT_EQ(openvdb::Vec3I(0, 1, 2), geo.tri()[0]);
            EXPECT_EQ(openvdb::Vec3I(3, 4, 5), geo.tri()[1]);
        }
    }
    std::remove(fileName.c_str());
}

TEST_F(Test_vdb_tool, GeometrySTLBinaryTriangleCount)
{
    using namespace openvdb::vdb_tool;
    if (!isLittleEndian()) GTEST_SKIP() << "Binary STL requires a little-endian host";

    Geometry source;
    source.vtx() = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    source.tri() = {{0, 1, 2}, {0, 3, 1}, {0, 2, 3}, {1, 3, 2}};
    std::ostringstream os;
    source.writeSTL(os);
    const std::string binary = os.str();
    const std::string fileName = "data/test_binary_triangle_count.stl";
    auto writeFile = [&](const std::string& data) {
        std::ofstream file(fileName, std::ios::binary);
        file.write(data.data(), static_cast<std::streamsize>(data.size()));
        file.close();
        return bool(file);
    };

    struct Counts { uint32_t declared, available; };
    const Counts cases[] = {
        {4, 4}, {4, 3}, {4, 1}, {4, 0}, {1, 1}, {0, 0},
        {std::numeric_limits<uint32_t>::max(), 1}
    };
    for (const auto& counts : cases) {
        SCOPED_TRACE(::testing::Message() << "declared=" << counts.declared
                                         << " available=" << counts.available);
        std::string data = binary.substr(0, 84 + 50 * counts.available);
        std::memcpy(&data[80], &counts.declared, sizeof(counts.declared));
        ASSERT_TRUE(writeFile(data));

        Geometry geo;
        std::ostringstream warning;
        auto* old = std::clog.rdbuf(warning.rdbuf());
        EXPECT_NO_THROW(geo.read(fileName, /*verbose=*/0));
        std::clog.rdbuf(old);

        ASSERT_EQ(3 * counts.available, geo.vtxCount());
        ASSERT_EQ(counts.available, geo.triCount());
        EXPECT_EQ(0u, geo.quadCount());
        for (uint32_t i = 0; i < counts.available; ++i) {
            EXPECT_EQ(openvdb::Vec3I(3 * i, 3 * i + 1, 3 * i + 2), geo.tri()[i]);
            for (int j = 0; j < 3; ++j) {
                EXPECT_EQ(source.vtx()[source.tri()[i][j]], geo.vtx()[3 * i + j]);
            }
        }
        if (counts.declared == counts.available) {
            EXPECT_TRUE(warning.str().empty());
        } else {
            EXPECT_NE(std::string::npos, warning.str().find(
                "header declares " + std::to_string(counts.declared) + " triangles"));
            EXPECT_NE(std::string::npos, warning.str().find(
                "contains " + std::to_string(counts.available)));
            EXPECT_NE(std::string::npos, warning.str().find("geometry may be incomplete"));
        }
    }

    // Keep rejecting partial headers/records, trailing bytes and understated counts.
    std::string understated = binary;
    const uint32_t fewerTriangles = 3;
    std::memcpy(&understated[80], &fewerTriangles, sizeof(fewerTriangles));
    for (const auto& malformed : {binary.substr(0, 83), binary.substr(0, binary.size() - 1),
                                 binary.substr(0, 84 + 50 + 1), binary + " ", understated}) {
        ASSERT_TRUE(writeFile(malformed));
        Geometry geo;
        geo.vtx().emplace_back(2, 3, 4);
        EXPECT_THROW(geo.read(fileName), std::invalid_argument);
        ASSERT_EQ(1u, geo.vtxCount());
        EXPECT_EQ(openvdb::Vec3f(2, 3, 4), geo.vtx()[0]);
        EXPECT_EQ(0u, geo.triCount());
    }
    std::remove(fileName.c_str());
}

#ifdef VDB_TOOL_USE_USD
// Hand-author a minimal USD ASCII (.usda) file containing one Mesh inside an Xform
// (translated by +10 along X) and one Points prim at the root, then read it back via
// the Geometry extension dispatcher. Verifies that:
//   - both Mesh and Points contribute to mVtx,
//   - the Xform on the Mesh's parent is baked into the vertex positions,
//   - triangles and quads are preserved as-is,
//   - the order of prims in the file matches the order of vertices in the output.
TEST_F(Test_vdb_tool, GeometryUSD)
{
    using namespace openvdb::vdb_tool;

    const std::string fileName = "data/test.usda";
    std::remove(fileName.c_str());

    {
        std::ofstream os(fileName);
        os << "#usda 1.0\n"
              "\n"
              "def Xform \"Root\"\n"
              "{\n"
              "    double3 xformOp:translate = (10, 0, 0)\n"
              "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
              "\n"
              "    def Mesh \"M\"\n"
              "    {\n"
              "        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]\n"
              "        int[] faceVertexCounts = [3, 4]\n"
              "        int[] faceVertexIndices = [0, 1, 2, 0, 1, 3, 2]\n"
              "    }\n"
              "}\n"
              "\n"
              "def Points \"P\"\n"
              "{\n"
              "    point3f[] points = [(100, 0, 0), (101, 0, 0), (102, 0, 0)]\n"
              "}\n";
    }
    ASSERT_TRUE(fileExists(fileName));

    Geometry geo;
    EXPECT_NO_THROW(geo.read(fileName));

    // 4 (mesh) + 3 (points) = 7 vertices; 1 triangle and 1 quad from the mesh.
    EXPECT_EQ(7u, geo.vtxCount());
    EXPECT_EQ(1u, geo.triCount());
    EXPECT_EQ(1u, geo.quadCount());
    EXPECT_TRUE(geo.isMesh());

    // Mesh vertices are translated by (+10, 0, 0) from the Xform parent.
    EXPECT_EQ(openvdb::Vec3f(10, 0, 0), geo.vtx()[0]);
    EXPECT_EQ(openvdb::Vec3f(11, 0, 0), geo.vtx()[1]);
    EXPECT_EQ(openvdb::Vec3f(10, 1, 0), geo.vtx()[2]);
    EXPECT_EQ(openvdb::Vec3f(11, 1, 0), geo.vtx()[3]);

    // Points prim has no parent Xform, so its positions are unmodified.
    EXPECT_EQ(openvdb::Vec3f(100, 0, 0), geo.vtx()[4]);
    EXPECT_EQ(openvdb::Vec3f(101, 0, 0), geo.vtx()[5]);
    EXPECT_EQ(openvdb::Vec3f(102, 0, 0), geo.vtx()[6]);

    // Topology indices are relative to the mesh's base (0 here).
    EXPECT_EQ(openvdb::Vec3I(0, 1, 2),    geo.tri()[0]);
    EXPECT_EQ(openvdb::Vec4I(0, 1, 3, 2), geo.quad()[0]);

    std::remove(fileName.c_str());
}// GeometryUSD
#endif// VDB_TOOL_USE_USD

#include "Calculator.h"

TEST_F(Test_vdb_tool, Calculator)
{
    using namespace openvdb::vdb_tool;

    auto approxEq = [](float a, float b, float tol = 1e-5f) {
        return std::fabs(a - b) <= tol * std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
    };

    {// RPN: identity, literal, simple binary op
      Calculator e;
      e.compile("$x");
      EXPECT_EQ( 0.0f, e.eval(0.0f));
      EXPECT_EQ( 3.5f, e.eval(3.5f));
      EXPECT_EQ(-7.0f, e.eval(-7.0f));

      e.compile("42");
      EXPECT_EQ(42.0f, e.eval());
      EXPECT_EQ(42.0f, e.eval(123.0f));

      e.compile("$x:2:+");
      EXPECT_EQ( 5.0f, e.eval( 3.0f));
      EXPECT_EQ(-1.0f, e.eval(-3.0f));
    }

    {// RPN: nontrivial expression with multiple operations
      Calculator e;
      e.compile("$x:sin:$x:pow2:2:*:+");// sin(x) + 2*x*x
      EXPECT_TRUE(approxEq(std::sin(1.5f) + 2.0f * 1.5f * 1.5f, e.eval(1.5f)));
      EXPECT_TRUE(approxEq(std::sin(0.0f) + 0.0f,               e.eval(0.0f)));
    }

    {// Infix: simple operators with standard precedence
      Calculator e;
      e.compile("2 + 3 * 4");
      EXPECT_EQ(14.0f, e.eval());// times binds tighter

      e.compile("(2 + 3) * 4");
      EXPECT_EQ(20.0f, e.eval());

      e.compile("10 - 4 - 3");// left-associative
      EXPECT_EQ(3.0f, e.eval());

      e.compile("2 ^ 3 ^ 2");// right-associative -> 2^(3^2) = 2^9 = 512
      EXPECT_EQ(512.0f, e.eval());
    }

    {// Infix: variable, named constants, unary minus
      Calculator e;
      e.compile("x");
      EXPECT_EQ(2.5f, e.eval(2.5f));

      e.compile("-x");
      EXPECT_EQ(-2.5f, e.eval(2.5f));

      e.compile("2 * -x");
      EXPECT_EQ(-5.0f, e.eval(2.5f));

      e.compile("pi");
      EXPECT_TRUE(approxEq(static_cast<float>(M_PI), e.eval()));

      e.compile("e");
      EXPECT_TRUE(approxEq(static_cast<float>(M_E), e.eval()));
    }

    {// Infix: function calls (unary and binary)
      Calculator e;
      e.compile("sin(x)");
      EXPECT_TRUE(approxEq(std::sin(0.7f), e.eval(0.7f)));

      e.compile("sqrt(x*x + 1)");
      EXPECT_TRUE(approxEq(std::sqrt(2.0f), e.eval(1.0f)));

      e.compile("pow(x, 3)");
      EXPECT_TRUE(approxEq(8.0f, e.eval(2.0f)));

      e.compile("max(x, 0)");
      EXPECT_EQ( 5.0f, e.eval( 5.0f));
      EXPECT_EQ( 0.0f, e.eval(-2.0f));

      e.compile("min(x, max(0, x*x - 1))");
      // x=0.5 -> max(0, -0.75)=0, min(0.5, 0)=0
      EXPECT_EQ(0.0f, e.eval(0.5f));
      // x=2 -> max(0, 3)=3, min(2, 3)=2
      EXPECT_EQ(2.0f, e.eval(2.0f));
    }

    {// Equivalence: same kernel expressed both ways must produce identical bytecode results
      Calculator rpn, infix;
      rpn.compile  ("$x:sin:$x:pow2:2:*:+");
      infix.compile("sin(x) + 2*x*x");
      for (float t : {-2.0f, -0.5f, 0.0f, 0.5f, 1.0f, 3.14159f}) {
          EXPECT_TRUE(approxEq(rpn.eval(t), infix.eval(t)))
              << "mismatch at x=" << t
              << ": rpn=" << rpn.eval(t)
              << " infix=" << infix.eval(t);
      }
    }

    {// Three-argument support: x, y, z in both infix and RPN, bound by
     // initializer-list (since eval(x,y,z) was removed).
      Calculator e;

      // Infix: bare identifiers y and z
      e.compile("x + y + z");
      EXPECT_EQ(6.0f, e.eval({1.0f, 2.0f, 3.0f}));
      EXPECT_EQ(0.0f, e.eval({0.0f, 0.0f, 0.0f}));
      EXPECT_THROW(e.eval(1.0f),     std::invalid_argument);// eval(x) cannot bind y or z

      e.compile("sin(x)*cos(y) + z*z");
      EXPECT_TRUE(approxEq(std::sin(0.7f)*std::cos(1.3f) + 4.0f,
                           e.eval({0.7f, 1.3f, 2.0f})));

      // RPN: $y and $z tokens
      e.compile("$x:$y:+:$z:+");
      EXPECT_EQ(6.0f, e.eval({1.0f, 2.0f, 3.0f}));

      // Same expression, infix vs RPN must agree on (x,y,z) inputs
      Calculator rpn, infix;
      rpn.compile  ("$x:$y:*:$z:+");
      infix.compile("x*y + z");
      for (auto xyz : std::initializer_list<std::array<float,3>>{
              {1.0f, 2.0f, 3.0f}, {-1.5f, 4.0f, 0.5f}, {0.0f, 0.0f, 7.0f}}) {
          EXPECT_TRUE(approxEq(rpn.eval({xyz[0], xyz[1], xyz[2]}),
                               infix.eval({xyz[0], xyz[1], xyz[2]})));
      }
    }

    {// Error paths
      Calculator e;
      EXPECT_THROW(e.compile(""),                  std::invalid_argument); // empty
      EXPECT_THROW(e.compile("foo(x)"),            std::invalid_argument); // unknown function
      EXPECT_THROW(e.compile("$x:notanop"),        std::invalid_argument); // leaves 2 values on stack (notanop is a variable)
      EXPECT_THROW(e.compile("(x + 1"),            std::invalid_argument); // mismatched (
      EXPECT_THROW(e.compile("x + 1)"),            std::invalid_argument); // mismatched )
      EXPECT_THROW(e.compile("$x:+"),              std::invalid_argument); // binary op with one operand
      EXPECT_THROW(e.compile("1:2:3"),             std::invalid_argument); // leaves 3 values on the stack
      EXPECT_THROW(e.compile("@"),                 std::invalid_argument); // bad infix character
    }

    {// Arbitrary variable names: discovered and exposed via variables()
      Calculator c;
      c.compile("foo + bar*2");
      ASSERT_EQ(2u, c.variables().size());
      EXPECT_EQ("foo", c.variables()[0]);   // order of first appearance
      EXPECT_EQ("bar", c.variables()[1]);

      const float values[] = {1.0f, 3.0f};
      EXPECT_EQ(7.0f, c.eval(values));      // 1 + 3*2
      EXPECT_EQ(7.0f, c.eval({1.0f, 3.0f}));// initializer-list form

      // Underscores and digits are valid in identifiers.
      c.compile("_a1 * _b2 + 1");
      ASSERT_EQ(2u, c.variables().size());
      EXPECT_EQ("_a1", c.variables()[0]);
      EXPECT_EQ("_b2", c.variables()[1]);
      EXPECT_EQ(7.0f, c.eval({2.0f, 3.0f}));

      // Repeated references resolve to the same slot.
      c.compile("alpha*alpha + alpha");
      ASSERT_EQ(1u, c.variables().size());
      EXPECT_EQ(12.0f, c.eval({3.0f}));     // 9 + 3
    }

    {// RPN with arbitrary names: '$foo' and 'foo' are equivalent
      Calculator c;
      c.compile("$alpha:$beta:+");
      ASSERT_EQ(2u, c.variables().size());
      EXPECT_EQ(7.0f, c.eval({3.0f, 4.0f}));

      c.compile("alpha:beta:*");
      EXPECT_EQ(12.0f, c.eval({3.0f, 4.0f}));
    }

    {// Constant names (pi, e) are not promoted to variables, with or without '$'
      Calculator c;
      c.compile("pi + e");
      EXPECT_TRUE(c.variables().empty());
      EXPECT_TRUE(approxEq(static_cast<float>(M_PI + M_E), c.eval()));

      c.compile("$pi:$e:+");
      EXPECT_TRUE(c.variables().empty());
      EXPECT_TRUE(approxEq(static_cast<float>(M_PI + M_E), c.eval()));
    }

    {// eval(x) throws on any variable other than `x`
      Calculator c;
      c.compile("foo + 1");
      EXPECT_THROW(c.eval(2.0f),  std::invalid_argument);

      // Matching case still works.
      c.compile("x + 1");
      EXPECT_EQ(3.0f, c.eval(2.0f));
    }

    {// initializer-list eval throws on size mismatch
      Calculator c;
      c.compile("x + y");
      EXPECT_THROW(c.eval({1.0f}),                 std::invalid_argument);
      EXPECT_THROW(c.eval({1.0f, 2.0f, 3.0f}),     std::invalid_argument);
      EXPECT_EQ(3.0f, c.eval({1.0f, 2.0f}));
    }

    {// Persistent memory via evalAndRemember(): the user's `x = y + z` case
      Calculator c;
      c.compile("x = y + z");
      EXPECT_EQ("x", c.resultName());        // trailing LHS captured
      EXPECT_FALSE(c.has("x"));              // nothing remembered yet

      const float result = c.evalAndRemember({{"y", 1.0f}, {"z", 2.0f}});
      EXPECT_EQ(3.0f, result);
      EXPECT_EQ(3.0f, c.get("x"));           // trailing-LHS value
      EXPECT_EQ(1.0f, c.get("y"));           // input
      EXPECT_EQ(2.0f, c.get("z"));           // input
      EXPECT_THROW(c.get("missing"),         std::invalid_argument);

      // Plain final expression: no result name, but inputs are still stored.
      c.compile("y + z");
      EXPECT_EQ("", c.resultName());
      c.evalAndRemember({{"y", 1.0f}, {"z", 2.0f}});
      EXPECT_FALSE(c.has("x"));
      EXPECT_EQ(1.0f, c.get("y"));
      EXPECT_EQ(2.0f, c.get("z"));
    }

    {// Persistent memory exposes intermediate slot values
      Calculator c;
      c.compile("t = x*x; r = sin(t); r + t");
      EXPECT_EQ("", c.resultName());         // final stmt has no LHS

      const float ref = std::sin(4.0f) + 4.0f;
      EXPECT_TRUE(approxEq(ref, c.evalAndRemember({{"x", 2.0f}})));
      EXPECT_EQ(2.0f, c.get("x"));           // input
      EXPECT_EQ(4.0f, c.get("t"));           // intermediate slot
      EXPECT_TRUE(approxEq(std::sin(4.0f), c.get("r"))); // intermediate slot

      // memory() returns the whole map.
      EXPECT_EQ(3u, c.memory().size());

      // compile() clears stale memory.
      c.compile("y + 1");
      EXPECT_TRUE(c.memory().empty());
      EXPECT_FALSE(c.has("t"));
    }

    {// Positional evalAndRemember + missing-binding error
      Calculator c;
      c.compile("a = x*x; a + 1");
      const float values[] = {3.0f};
      EXPECT_EQ(10.0f, c.evalAndRemember(values));
      EXPECT_EQ(3.0f, c.get("x"));
      EXPECT_EQ(9.0f, c.get("a"));

      // Missing binding via the map form.
      EXPECT_THROW(c.evalAndRemember(std::unordered_map<std::string, float>{}),
                   std::invalid_argument);

      // eval() (const, no memory) does not populate mMemory.
      c.compile("y + 1");
      c.eval({{"y", 1.0f}});                 // const map overload
      EXPECT_FALSE(c.has("y"));              // still empty
    }

    {// By-name lookup: variableIndex and the map-based eval overload
      Calculator c;
      c.compile("foo + bar*2");
      EXPECT_EQ(0, c.variableIndex("foo"));
      EXPECT_EQ(1, c.variableIndex("bar"));
      EXPECT_EQ(-1, c.variableIndex("missing"));

      // Cached-index pattern: index lookup once, fill values per call.
      const int foo_i = c.variableIndex("foo");
      const int bar_i = c.variableIndex("bar");
      float values[2];
      values[foo_i] = 1.0f;
      values[bar_i] = 3.0f;
      EXPECT_EQ(7.0f, c.eval(values));

      // Map-based eval: convenient but slower.
      EXPECT_EQ(7.0f, c.eval(std::unordered_map<std::string, float>{
                                {"foo", 1.0f}, {"bar", 3.0f}}));
      // Missing binding throws.
      EXPECT_THROW(c.eval(std::unordered_map<std::string, float>{
                            {"foo", 1.0f}}), std::invalid_argument);
      // Extra entries are ignored.
      EXPECT_EQ(7.0f, c.eval(std::unordered_map<std::string, float>{
                                {"foo", 1.0f}, {"bar", 3.0f}, {"extra", 99.0f}}));
    }

    {// Single assignment: the LHS of the final statement is documentation
      Calculator c;
      c.compile("x = y + z");
      ASSERT_EQ(2u, c.variables().size());   // only RHS names are inputs
      EXPECT_EQ("y", c.variables()[0]);
      EXPECT_EQ("z", c.variables()[1]);
      EXPECT_EQ(5.0f, c.eval({2.0f, 3.0f}));

      // The LHS may also name an input; semantically still just documentation.
      c.compile("x = x*x + 1");
      ASSERT_EQ(1u, c.variables().size());
      EXPECT_EQ("x", c.variables()[0]);
      EXPECT_EQ(5.0f, c.eval(2.0f));
    }

    {// Multi-statement: intermediate assignments allocate local slots
      Calculator c;
      c.compile("t = x*x; t + sin(t)");
      ASSERT_EQ(1u, c.variables().size());   // 't' is a slot, not an input
      EXPECT_EQ("x", c.variables()[0]);
      const float ref = 4.0f + std::sin(4.0f);
      EXPECT_TRUE(approxEq(ref, c.eval(2.0f)));

      // Slot reassignment reuses the same storage.
      c.compile("t = 1; t = t + 2; t = t*3; t");
      EXPECT_TRUE(c.variables().empty());
      EXPECT_EQ(9.0f, c.eval());         // ((1+2)*3) = 9; x ignored

      // Slots can shadow input names — after `x = x*2`, subsequent reads of
      // `x` read the slot, not the input. Final statement returns slot.
      c.compile("x = x*2; x + 1");
      ASSERT_EQ(1u, c.variables().size());
      EXPECT_EQ("x", c.variables()[0]);
      EXPECT_EQ(11.0f, c.eval(5.0f));        // (5*2)+1
    }

    {// Compound assignment operators (+=, -=, *=, /=, %=) desugar to
     // "x = x <op> (rhs)". Verifies each operator and that the rhs is
     // parenthesized so precedence is preserved.
      Calculator c;
      c.compile("x += 1");                  // x = x + (1)
      EXPECT_EQ(6.0f, c.eval(5.0f));
      c.compile("x -= 2");                  // x = x - (2)
      EXPECT_EQ(3.0f, c.eval(5.0f));
      c.compile("x *= 3");                  // x = x * (3)
      EXPECT_EQ(15.0f, c.eval(5.0f));
      c.compile("x /= 4");                  // x = x / (4)
      EXPECT_EQ(2.5f, c.eval(10.0f));
      c.compile("x %= 3");                  // x = x % (3)
      EXPECT_EQ(2.0f, c.eval(5.0f));

      // Precedence: "x *= a + b" must be "x = x*(a+b)" = 5*(1+2) = 15, not
      // "x*a + b" = 5*1 + 2 = 7.
      c.compile("a = 1; b = 2; x *= a + b; x");
      EXPECT_EQ(15.0f, c.eval(5.0f));

      // Works as an intermediate statement too, updating an existing slot.
      c.compile("t = 10; t += 5; t");
      EXPECT_EQ(15.0f, c.eval());

      // A compound operator with an invalid (non-identifier) target still
      // reports the assignment-target error rather than silently desugaring.
      EXPECT_THROW(c.compile("a + b *= c"), std::invalid_argument);
    }

    {// OpenVDB AX-style sigils are stripped so simple kernels are portable
     // between -forValues and -ax: "@x", "f@x", "v@x" all normalize to the
     // plain variable "x".
      Calculator c;
      c.compile("@x + 1");                  // '@' dropped -> x + 1
      ASSERT_EQ(1u, c.variables().size());
      EXPECT_EQ("x", c.variables()[0]);
      EXPECT_EQ(6.0f, c.eval(5.0f));

      c.compile("f@x += 1");                // typed sigil + compound assign
      ASSERT_EQ(1u, c.variables().size());
      EXPECT_EQ("x", c.variables()[0]);     // "f" prefix stripped, not a new var
      EXPECT_EQ(6.0f, c.eval(5.0f));

      c.compile("v@x * 2");                 // vec-type sigil letter also stripped
      EXPECT_EQ("x", c.variables()[0]);
      EXPECT_EQ(10.0f, c.eval(5.0f));

      // Sigil in a sub-expression / after an operator boundary.
      c.compile("2 * f@x + 1");
      EXPECT_EQ("x", c.variables()[0]);
      EXPECT_EQ(11.0f, c.eval(5.0f));       // 2*5 + 1
    }

    {// Multi-statement: trailing semicolons and whitespace are tolerated
      Calculator c;
      EXPECT_NO_THROW(c.compile("t = x*x;  ;  t + 1;"));
      EXPECT_EQ(5.0f, c.eval(2.0f));         // 4 + 1
    }

    {// Extended operators: modulo, comparisons, logical, ternary if()
      Calculator c;

      // Modulo, both punctuation and word
      c.compile("7 % 3");        EXPECT_EQ(1.0f, c.eval());
      c.compile("$x:3:mod");     EXPECT_EQ(1.0f, c.eval(7.0f));
      c.compile("fmod(10, 3)");  EXPECT_EQ(1.0f, c.eval());

      // Comparisons return 1.0 / 0.0
      c.compile("1 < 2");        EXPECT_EQ(1.0f, c.eval());
      c.compile("2 < 1");        EXPECT_EQ(0.0f, c.eval());
      c.compile("1 <= 1");       EXPECT_EQ(1.0f, c.eval());
      c.compile("2 >= 3");       EXPECT_EQ(0.0f, c.eval());
      c.compile("3 == 3");       EXPECT_EQ(1.0f, c.eval());
      c.compile("3 != 3");       EXPECT_EQ(0.0f, c.eval());

      // Logical
      c.compile("1 && 1");       EXPECT_EQ(1.0f, c.eval());
      c.compile("1 && 0");       EXPECT_EQ(0.0f, c.eval());
      c.compile("0 || 0");       EXPECT_EQ(0.0f, c.eval());
      c.compile("0 || 1");       EXPECT_EQ(1.0f, c.eval());
      c.compile("!0");           EXPECT_EQ(1.0f, c.eval());
      c.compile("!1");           EXPECT_EQ(0.0f, c.eval());

      // Ternary via if() / select()
      c.compile("if(1, 10, 20)");      EXPECT_EQ(10.0f, c.eval());
      c.compile("if(0, 10, 20)");      EXPECT_EQ(20.0f, c.eval());
      c.compile("select(1, 10, 20)");  EXPECT_EQ(10.0f, c.eval());

      // Combined inside a larger expression
      c.compile("if(x > 0, sqrt(x), 0)");
      EXPECT_EQ(0.0f, c.eval(-4.0f));
      EXPECT_EQ(2.0f, c.eval( 4.0f));
    }

    {// switch(selector, k1, v1, ..., kN, vN, default)
      Calculator c;

      // Basic case-match
      c.compile("switch(1, 0, 100, 1, 200, 2, 300, 999)");
      EXPECT_EQ(200.0f, c.eval());
      c.compile("switch(2, 0, 100, 1, 200, 2, 300, 999)");
      EXPECT_EQ(300.0f, c.eval());

      // No match → default
      c.compile("switch(5, 0, 100, 1, 200, 2, 300, 999)");
      EXPECT_EQ(999.0f, c.eval());

      // First match wins (k=1 appears twice)
      c.compile("switch(1, 1, 10, 1, 20, 99)");
      EXPECT_EQ(10.0f, c.eval());

      // Minimal: 1 case + default
      c.compile("switch(7, 7, 42, 99)");
      EXPECT_EQ(42.0f, c.eval());
      c.compile("switch(8, 7, 42, 99)");
      EXPECT_EQ(99.0f, c.eval());

      // Selector is a variable
      c.compile("switch(x, 0, 10, 1, 20, 2, 30, -1)");
      EXPECT_EQ(10.0f, c.eval(0.0f));
      EXPECT_EQ(20.0f, c.eval(1.0f));
      EXPECT_EQ(30.0f, c.eval(2.0f));
      EXPECT_EQ(-1.0f, c.eval(7.0f));

      // Case-value can also be a variable: switch(0, 0, x, ...) returns x
      c.compile("switch(0, 0, x, 999)");
      EXPECT_EQ(3.14f, c.eval(3.14f));

      // Arity errors: 3 args (too few) and 5 args (odd)
      EXPECT_THROW(c.compile("switch(1, 0, 100)"),       std::invalid_argument);
      EXPECT_THROW(c.compile("switch(1, 0, 100, 200, 300)"), std::invalid_argument);
    }

    {// Extended functions: hyperbolic, atan2, hypot, step, clamp, mix, smoothstep, sign, round, trunc
      Calculator c;

      c.compile("sinh(0)");        EXPECT_EQ(0.0f, c.eval());
      c.compile("cosh(0)");        EXPECT_EQ(1.0f, c.eval());
      c.compile("tanh(0)");        EXPECT_EQ(0.0f, c.eval());
      c.compile("asinh(0)");       EXPECT_EQ(0.0f, c.eval());
      c.compile("acosh(1)");       EXPECT_EQ(0.0f, c.eval());
      c.compile("atanh(0)");       EXPECT_EQ(0.0f, c.eval());

      c.compile("atan2(1, 1)");
      EXPECT_TRUE(approxEq(static_cast<float>(M_PI / 4.0), c.eval()));
      c.compile("hypot(3, 4)");    EXPECT_EQ(5.0f, c.eval());

      c.compile("step(1, 0.5)");   EXPECT_EQ(0.0f, c.eval());// x < edge → 0
      c.compile("step(1, 1.5)");   EXPECT_EQ(1.0f, c.eval());// x >= edge → 1

      c.compile("clamp(5, 0, 3)"); EXPECT_EQ(3.0f, c.eval());
      c.compile("clamp(-1, 0, 3)");EXPECT_EQ(0.0f, c.eval());
      c.compile("clamp(2, 0, 3)"); EXPECT_EQ(2.0f, c.eval());

      c.compile("mix(0, 10, 0.5)");   EXPECT_EQ(5.0f, c.eval());
      c.compile("lerp(0, 10, 0.25)"); EXPECT_EQ(2.5f, c.eval());

      c.compile("smoothstep(0, 1, 0.5)"); EXPECT_EQ(0.5f, c.eval());
      c.compile("smoothstep(0, 1, -1)");  EXPECT_EQ(0.0f, c.eval());
      c.compile("smoothstep(0, 1, 2)");   EXPECT_EQ(1.0f, c.eval());

      c.compile("sign(0)");        EXPECT_EQ(0.0f, c.eval());
      c.compile("sign(-3.5)");     EXPECT_EQ(-1.0f, c.eval());
      c.compile("sign(7)");        EXPECT_EQ(1.0f, c.eval());

      c.compile("round(2.4)");     EXPECT_EQ(2.0f, c.eval());
      c.compile("round(2.6)");     EXPECT_EQ(3.0f, c.eval());
      c.compile("trunc(2.9)");     EXPECT_EQ(2.0f, c.eval());
      c.compile("trunc(-2.9)");    EXPECT_EQ(-2.0f, c.eval());
    }

    {// No-arg eval() for constant expressions
      Calculator c;
      c.compile("1+2+3");
      EXPECT_TRUE(c.variables().empty());
      EXPECT_EQ(6.0f, c.eval());            // no dummy argument needed

      c.compile("sin(pi/4)*2");
      EXPECT_TRUE(c.variables().empty());
      EXPECT_TRUE(approxEq(std::sin(static_cast<float>(M_PI)/4.0f)*2.0f, c.eval()));

      // Throws when the expression actually references a variable.
      c.compile("x + 1");
      EXPECT_THROW(c.eval(), std::invalid_argument);
    }

    {// New named constants
      Calculator c;
      c.compile("tau");
      EXPECT_TRUE(approxEq(static_cast<float>(2.0 * M_PI), c.eval()));
      c.compile("phi");
      EXPECT_TRUE(approxEq(1.6180339887498949f, c.eval()));
      c.compile("inf");
      EXPECT_TRUE(std::isinf(c.eval()));
      c.compile("nan");
      EXPECT_TRUE(std::isnan(c.eval()));

      // Assignment to constants is rejected for the new constants too.
      EXPECT_THROW(c.compile("tau = 1; tau"), std::invalid_argument);
      EXPECT_THROW(c.compile("inf = 0; inf"), std::invalid_argument);
    }

    {// Operator precedence: comparisons bind tighter than logical, looser than arithmetic
      Calculator c;
      c.compile("1 + 2 == 3 && 1");       EXPECT_EQ(1.0f, c.eval());// (1+2)==3 && 1 → 1
      c.compile("1 < 2 && 3 > 2");        EXPECT_EQ(1.0f, c.eval());
      c.compile("x > 0 && x < 10");
      EXPECT_EQ(1.0f, c.eval(5.0f));
      EXPECT_EQ(0.0f, c.eval(-1.0f));
      EXPECT_EQ(0.0f, c.eval(15.0f));
    }

    {// Lazy if(): only the taken branch is evaluated. Without lazy semantics,
     // these expressions would either crash or produce inf/nan.
      Calculator c;
      c.compile("if(1, 42, 1/0)");
      EXPECT_EQ(42.0f, c.eval());      // 1/0 in non-taken branch is skipped

      c.compile("if(0, 1/0, 99)");
      EXPECT_EQ(99.0f, c.eval());      // again the bad branch is skipped

      // Signed square root: avoids sqrt of a negative number when x>=0.
      c.compile("if(x>=0, sqrt(x), -sqrt(-x))");
      EXPECT_EQ(3.0f, c.eval(9.0f));
      EXPECT_EQ(-3.0f, c.eval(-9.0f));

      // Nested: only one inner branch survives.
      c.compile("if(1, if(0, 100, 200), 300)");
      EXPECT_EQ(200.0f, c.eval());
      c.compile("if(0, if(1, 100, 200), 300)");
      EXPECT_EQ(300.0f, c.eval());
    }

    {// Constant folding: the bytecode for "1+2+3" should collapse to a
     // single PushLit.
      Calculator c;
      c.compile("1+2+3");
      EXPECT_EQ(1u, c.size());
      EXPECT_EQ(6.0f, c.eval());

      c.compile("2*pi");
      EXPECT_EQ(1u, c.size());
      EXPECT_TRUE(approxEq(static_cast<float>(2.0 * M_PI), c.eval()));

      c.compile("sqrt(16) + abs(-3)");
      EXPECT_EQ(1u, c.size());
      EXPECT_EQ(7.0f, c.eval());

      // Variable references prevent folding for the entire expression.
      c.compile("x + 1");
      EXPECT_EQ(3u, c.size());// PushVar x, PushLit 1, Add
      EXPECT_EQ(3.0f, c.eval(2.0f));
    }

    {// disassemble(): just confirm it returns a non-empty string with the
     // expected opcode names. Strict pattern matching would be brittle.
      Calculator c;
      c.compile("x*x + 1");
      const std::string out = c.disassemble();
      EXPECT_TRUE(out.find("PushVar") != std::string::npos);
      EXPECT_TRUE(out.find("Mul")     != std::string::npos);
      EXPECT_TRUE(out.find("Add")     != std::string::npos);
      EXPECT_TRUE(out.find("PushLit") != std::string::npos);
    }

    {// Batched eval_n
      Calculator c;
      c.compile("sin(x) + 1");
      constexpr size_t N = 5;
      const float in[N]  = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
      float out[N] = {};
      c.eval_n(in, out, N);
      for (size_t i = 0; i < N; ++i) {
          EXPECT_TRUE(approxEq(std::sin(in[i]) + 1.0f, out[i]));
      }

      // Custom variable name.
      c.compile("v*v");
      const float in2[3] = {2.0f, 3.0f, 4.0f};
      float out2[3] = {};
      c.eval_n(in2, out2, 3, "v");
      EXPECT_EQ(4.0f,  out2[0]);
      EXPECT_EQ(9.0f,  out2[1]);
      EXPECT_EQ(16.0f, out2[2]);

      // Constant expression: broadcast.
      c.compile("42");
      float out3[3] = {};
      c.eval_n(nullptr, out3, 3);
      EXPECT_EQ(42.0f, out3[0]);
      EXPECT_EQ(42.0f, out3[1]);
      EXPECT_EQ(42.0f, out3[2]);

      // Wrong variable name throws.
      c.compile("x + 1");
      float dummy[1];
      EXPECT_THROW(c.eval_n(in, dummy, 1, "y"), std::invalid_argument);
    }

    {// Column-aware error messages include "column N" and a caret line.
      // ('#' is a genuinely invalid character; '@' is now stripped as an
      //  AX sigil so it can no longer serve as the "bad char" here.)
      Calculator c;
      try {
          c.compile("1 + # + 2");
          FAIL() << "expected throw on '#'";
      } catch (const std::exception &e) {
          const std::string what = e.what();
          EXPECT_TRUE(what.find("column") != std::string::npos)
              << "error missing column info: " << what;
          EXPECT_TRUE(what.find("^") != std::string::npos)
              << "error missing caret marker: " << what;
      }
    }

    {// User-defined functions (def name(p1, p2, ...) = body)
      Calculator c;

      // Single-argument
      c.compile("def sq(x) = x*x; sq(3)");
      EXPECT_EQ(9.0f, c.eval());

      // Multiple calls
      c.compile("def sq(x) = x*x; sq(3) + sq(4)");
      EXPECT_EQ(25.0f, c.eval());

      // Two parameters
      c.compile("def hyp(a, b) = sqrt(a*a + b*b); hyp(3, 4)");
      EXPECT_EQ(5.0f, c.eval());

      // Composition: cube via square
      c.compile("def sq(x) = x*x; def cu(x) = x*sq(x); cu(3)");
      EXPECT_EQ(27.0f, c.eval());

      // Lazy if inside a UDF body still lazy:
      c.compile("def safe_inv(x) = if(x==0, 0, 1/x); safe_inv(0) + safe_inv(2)");
      EXPECT_EQ(0.5f, c.eval());

      // Inputs flow through: def's parameter is independent of the caller's name.
      // Here the def has parameter `t`; the caller passes its `x` as the argument.
      c.compile("def square(t) = t*t; square(x) + x");
      EXPECT_EQ(20.0f, c.eval(4.0f));// 16 + 4

      // Error: free variable in def body.
      EXPECT_THROW(c.compile("def f(x) = x + y; f(1)"),
                   std::invalid_argument);

      // Error: recursion (forward reference to self).
      EXPECT_THROW(c.compile("def f(x) = f(x-1); f(3)"),
                   std::invalid_argument);

      // Error: wrong argument count.
      EXPECT_THROW(c.compile("def f(x, y) = x+y; f(1)"),
                   std::invalid_argument);
      EXPECT_THROW(c.compile("def f(x) = x; f(1, 2)"),
                   std::invalid_argument);

      // Error: def cannot be the final statement.
      EXPECT_THROW(c.compile("def f(x) = x*x"),
                   std::invalid_argument);

      // Error: cannot redefine built-in.
      EXPECT_THROW(c.compile("def sin(x) = x; sin(0)"),
                   std::invalid_argument);

      // Error: duplicate def.
      EXPECT_THROW(c.compile("def f(x) = x; def f(y) = y+1; f(2)"),
                   std::invalid_argument);
    }

    {// Multi-statement error paths
      Calculator c;
      // Intermediate plain expression strands a value.
      EXPECT_THROW(c.compile("x + 1; x + 2"),        std::invalid_argument);
      // Invalid LHS identifier.
      EXPECT_THROW(c.compile("1+1 = x"),             std::invalid_argument);
      // Assignment to a reserved constant name.
      EXPECT_THROW(c.compile("pi = 3.14; pi"),       std::invalid_argument);
      EXPECT_THROW(c.compile("e = 1; e"),            std::invalid_argument);
      // Empty RHS.
      EXPECT_THROW(c.compile("t = ; t"),             std::invalid_argument);
      // Chained '=' is not supported (no '==').
      EXPECT_THROW(c.compile("a = b = 1"),           std::invalid_argument);
      // Mixing assignment with RPN markers is rejected.
      EXPECT_THROW(c.compile("t = $x; t"),           std::invalid_argument);
      EXPECT_THROW(c.compile("t = x ; $x"),          std::invalid_argument);
    }

    {// Parallel sanity check: a Calculator is re-entrant; many threads can call eval()
     // concurrently on the same instance via tools::foreach.
      Calculator expr;
      expr.compile("sin(x) + 2*x*x");

      // Build a small float grid with active values 0..N-1, run the kernel
      // through the same path Tool::forValues uses, and verify each cell.
      openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(0.0f);
      auto acc = grid->getAccessor();
      constexpr int N = 4096;
      for (int i = 0; i < N; ++i) acc.setValue(openvdb::Coord(i, 0, 0), float(i));

      openvdb::tools::foreach(grid->beginValueOn(),
          [&expr](const openvdb::FloatGrid::ValueOnIter &it) {
              it.setValue(expr.eval(*it));
          });

      for (int i = 0; i < N; ++i) {
          const float v   = float(i);
          const float ref = std::sin(v) + 2.0f * v * v;
          EXPECT_TRUE(approxEq(ref, acc.getValue(openvdb::Coord(i, 0, 0)), 1e-3f))
              << "i=" << i;
      }
    }
}// Calculator

TEST_F(Test_vdb_tool, ActionCalc)
{
    using namespace openvdb::vdb_tool;

    // Run @a cmd through a fresh Parser. Returns whatever the action wrote
    // to std::clog so tests can assert on the user-visible echo. State on
    // p (notably p.processor.memory()) is preserved for post-run inspection.
    auto runCapture = [](Parser &p, const std::string &cmd) -> std::string {
        auto args = getArgs(cmd);
        std::ostringstream oss;
        auto *old = std::clog.rdbuf(oss.rdbuf());
        try {
            p.parse(int(args.size()), args.data());
            p.run();
        } catch (...) {
            std::clog.rdbuf(old);
            throw;
        }
        std::clog.rdbuf(old);
        return oss.str();
    };

    // Note: getArgs() tokenizes on whitespace only and does not strip shell
    // quotes, so kernel values are passed bare (no surrounding apostrophes).

    {// 1. Plain expression: trailing statement has no LHS, so the result
     //    is echoed and nothing meaningful lands in the Processor's memory.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet -calc kernel=1+2+3");
      EXPECT_NE(std::string::npos, out.find("6")) << "expected '6' in: " << out;
    }

    {// 2. Single assignment: trailing LHS is silent on -calc, but the value
     //    is written to memory under that name.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet -calc kernel=x=1+2");
      EXPECT_EQ("", out);// silent on trailing assignment
      ASSERT_TRUE(p.processor.memory().isSet("x"));
      EXPECT_EQ(3.0f, strTo<float>(p.processor.memory().get("x")));
    }

    {// 3. Multi-statement: intermediate slot and trailing LHS both land in
     //    memory; the action remains silent because the final stmt assigns.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet -calc kernel=a=1+2;b=a*3");
      EXPECT_EQ("", out);
      ASSERT_TRUE(p.processor.memory().isSet("a"));
      ASSERT_TRUE(p.processor.memory().isSet("b"));
      EXPECT_EQ(3.0f, strTo<float>(p.processor.memory().get("a")));
      EXPECT_EQ(9.0f, strTo<float>(p.processor.memory().get("b")));
    }

    {// 4. Reading values seeded by a prior -eval, with a plain trailing
     //    statement so the result is echoed.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet -eval {2:@x} -calc kernel=3*x+1");
      EXPECT_NE(std::string::npos, out.find("7")) << "expected '7' in: " << out;
    }

    {// 5. Chained -calc: the second kernel reads what the first wrote.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p,
          "vdb_tool -quiet -calc kernel=a=4 -calc kernel=b=a+1");
      EXPECT_EQ("", out);// both kernels end in assignments
      EXPECT_EQ(4.0f, strTo<float>(p.processor.memory().get("a")));
      EXPECT_EQ(5.0f, strTo<float>(p.processor.memory().get("b")));
    }

    {// 6. Referencing an undefined variable throws at run time with a
     //    message naming the offending identifier.
      Parser p({});
      p.finalize();
      auto args = getArgs("vdb_tool -quiet -calc kernel=undef+1");
      p.parse(int(args.size()), args.data());
      try {
          p.run();
          FAIL() << "expected -calc to throw on undefined variable";
      } catch (const std::exception &e) {
          const std::string what = e.what();
          EXPECT_NE(std::string::npos, what.find("undef"))
              << "error did not name the offending variable: " << what;
      }
    }

    {// 7a. Bare positional kernel: greedy-anonymous parsing accepts
     //     "-calc x=1+2" alongside "-calc kernel=x=1+2", because -calc's
     //     anonymous option is registered with the greedy flag.
      Parser p({});
      p.finalize();
      runCapture(p, "vdb_tool -quiet -calc x=1+2");
      ASSERT_TRUE(p.processor.memory().isSet("x"));
      EXPECT_EQ(3.0f, strTo<float>(p.processor.memory().get("x")));

      // Plain expression as a bare positional still echoes the result.
      Parser p2({});
      p2.finalize();
      const std::string out = runCapture(p2, "vdb_tool -quiet -calc 1+2+3");
      EXPECT_NE(std::string::npos, out.find("6")) << "expected '6' in: " << out;
    }

    {// 7b. Reading an input doesn't rewrite it in memory. The float-formatted
     //     "0.000000" rewrite previously broke downstream int comparators
     //     (e.g. -for / -if integer ops).
      Parser p({});
      p.finalize();
      runCapture(p, "vdb_tool -quiet -eval {7:@n} -calc kernel=n");
      ASSERT_TRUE(p.processor.memory().isSet("n"));
      EXPECT_EQ("7", p.processor.memory().get("n"));// not "7.000000"
    }

    {// 7c. An input reassigned via trailing LHS IS overwritten (the new
     //     value is what the user explicitly asked for).
      Parser p({});
      p.finalize();
      runCapture(p, "vdb_tool -quiet -eval {5:@n} -calc kernel=n=n+1");
      EXPECT_EQ(6.0f, strTo<float>(p.processor.memory().get("n")));
    }

    {// 8. A memory entry that isn't a valid float (e.g. set with the typo
     //    "{n:@n}" instead of "{0:@n}") produces a diagnostic naming the
     //    variable and showing the stored value.
      Parser p({});
      p.finalize();
      auto args = getArgs("vdb_tool -quiet -eval {n:@n} -calc kernel=n+1");
      p.parse(int(args.size()), args.data());
      try {
          p.run();
          FAIL() << "expected -calc to throw on non-numeric variable value";
      } catch (const std::exception &e) {
          const std::string what = e.what();
          EXPECT_NE(std::string::npos, what.find("\"n\""))   // names the variable
              << "error did not name the offending variable: " << what;
          EXPECT_NE(std::string::npos, what.find("not a valid float"))
              << "error did not describe the float-parse failure: " << what;
      }
    }

    {// file= reads the expression from a file instead of kernel=
      { std::ofstream f("data/test_calc_prog.txt"); f << "a = 6; b = a * 7\n"; }
      Parser p({});
      p.finalize();
      runCapture(p, "vdb_tool -quiet -calc file=data/test_calc_prog.txt");
      ASSERT_TRUE(p.processor.memory().isSet("b"));
      EXPECT_EQ(42.0f, strTo<float>(p.processor.memory().get("b")));
    }

    {// file= on a non-existent path throws a clear error
      Parser p({});
      p.finalize();
      EXPECT_THROW(runCapture(p, "vdb_tool -quiet -calc file=data/no_such_calc_file.txt"),
                   std::exception);
    }
}// ActionCalc

TEST_F(Test_vdb_tool, ActionForValuesGreedy)
{
    // The three forValues actions also register their `kernel` option with
    // the greedy flag, so a bare positional kernel works alongside the
    // explicit kernel='...' form even with multi-option actions where
    // other options like `keep=` must still parse normally. The voxel
    // value is bound to the variable "v"; any other identifier in the
    // kernel must already be set in Processor memory (else an error).
    using namespace openvdb::vdb_tool;

    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere -forOnValues sin(v)+1");
      Tool t(int(args.size()), args.data());
      t.run();
    });

    EXPECT_NO_THROW({
      // Bare kernel with assignment ('=' embedded), alongside a named option.
      auto args = getArgs("vdb_tool -quiet -sphere -forOnValues v=v+1 keep=true");
      Tool t(int(args.size()), args.data());
      t.run();
    });

    EXPECT_NO_THROW({
      // Explicit kernel= form continues to work.
      auto args = getArgs("vdb_tool -quiet -sphere -forOnValues kernel=2*v");
      Tool t(int(args.size()), args.data());
      t.run();
    });

    EXPECT_NO_THROW({
      // Mixing the voxel variable v with a memory-resolved constant.
      auto args = getArgs("vdb_tool -quiet -eval {2:@scale} -sphere -forOnValues scale*v+1");
      Tool t(int(args.size()), args.data());
      t.run();
    });

    EXPECT_NO_THROW({
      // use= renames the voxel variable. "x" is now the voxel
      // input (not a memory lookup), and the rest of the kernel uses it
      // freely.
      auto args = getArgs("vdb_tool -quiet -sphere -forOnValues sin(x)+1 use=x");
      Tool t(int(args.size()), args.data());
      t.run();
    });

    EXPECT_NO_THROW({
      // use= renames AND a memory variable is still resolved correctly.
      auto args = getArgs("vdb_tool -quiet -eval {3:@scale} -sphere -forOnValues scale*y use=y");
      Tool t(int(args.size()), args.data());
      t.run();
    });

    {// A kernel that references an unbound (non-"v") variable should throw
     // with mErrorOnWarning enabled. The default Tool path swallows the
     // error and logs a "skipping" message, so trigger the strict path by
     // adding -on-warning=throw equivalent (just observe the log path here
     // by checking the grid wasn't transformed — we can't easily without
     // intermediate inspection; instead, drive the Calculator's variable
     // discovery directly).
      Calculator c;
      c.compile("a*v+1");
      ASSERT_EQ(2u, c.variables().size());
      // "v" and "a" should both appear; the action implementation would
      // try to bind "a" from memory and throw if absent.
      const auto &vars = c.variables();
      EXPECT_TRUE((vars[0] == "a" && vars[1] == "v") ||
                  (vars[0] == "v" && vars[1] == "a"));
    }
}// ActionForValuesGreedy

TEST_F(Test_vdb_tool, ActionForValuesStencil)
{
    // -forValues supports relative neighbor access via v(dx, dy, dz). At
    // every active voxel the kernel sees the current value plus values of
    // arbitrary neighbors fetched through a per-thread const accessor; the
    // grid is internally deep-copied so reads are from a stable snapshot.
    using namespace openvdb::vdb_tool;
    using GridT = openvdb::FloatGrid;

    // Build a 5×5×5 grid where each voxel stores its x-coordinate (so the
    // x-derivative kernel v(1,0,0) - v(-1,0,0) has a known answer of 2.0
    // at every interior voxel, regardless of voxel topology).
    GridT::Ptr grid = GridT::create(0.0f);
    auto acc = grid->getAccessor();
    for (int i = 0; i <= 4; ++i)
      for (int j = 0; j <= 4; ++j)
        for (int k = 0; k <= 4; ++k) {
            acc.setValue(openvdb::Coord(i, j, k), static_cast<float>(i));
        }

    // Compile and run the stencil kernel through the Calculator + neighbor
    // binding plumbing. Build the Tool from a config so the action wiring
    // is the production path (not a bespoke API).
    {
      auto args = getArgs("vdb_tool -quiet");
      Tool tool(int(args.size()), args.data());
      // Inject our prebuilt grid into the Tool's stack via parser plumbing.
      // (The Tool doesn't expose a public "addGrid" but it offers writeFile.)
      // Easier: write to disk, then drive the full -read / -forOnValues / -read pipeline.
      const std::string tmp = "data/test_stencil_in.vdb";
      openvdb::io::File(tmp).write({grid});
      auto args2 = getArgs("vdb_tool -quiet -read " + tmp +
                          " -forOnValues v(1,0,0)-v(-1,0,0)"
                          " -write data/test_stencil_out.vdb");
      Tool t2(int(args2.size()), args2.data());
      EXPECT_NO_THROW(t2.run());
    }

    // Read the result back and verify the interior values.
    GridT::Ptr result;
    {
      openvdb::io::File f("data/test_stencil_out.vdb");
      f.open();
      auto baseGrid = f.readGrid(f.beginName().gridName());
      result = openvdb::gridPtrCast<GridT>(baseGrid);
    }
    ASSERT_TRUE(result != nullptr);
    auto racc = result->getConstAccessor();
    // Interior x-derivative should equal 2.0 (= (i+1) - (i-1)).
    for (int i = 1; i <= 3; ++i)
      for (int j = 0; j <= 4; ++j)
        for (int k = 0; k <= 4; ++k) {
            const float got = racc.getValue(openvdb::Coord(i, j, k));
            EXPECT_NEAR(2.0f, got, 1e-5f) << "at (" << i << "," << j << "," << k << ")";
        }
}// ActionForValuesStencil

TEST_F(Test_vdb_tool, ActionForValuesWideStencil)
{
    // Regression: -forValues must handle kernels with more than 64 distinct
    // input variables. Each neighbor tap v(dx,dy,dz) is a separate Calculator
    // input variable, so a 5×5×5 = 125-tap stencil exposes 125 of them. An
    // earlier implementation copied inputs into a fixed float[64] buffer
    // guarded only by an assert (a no-op under NDEBUG), overflowing the stack
    // in release builds. The buffer is now sized dynamically per thread.
    using namespace openvdb::vdb_tool;
    using GridT = openvdb::FloatGrid;

    // 9×9×9 grid where each voxel stores its x-coordinate. Averaging all 125
    // taps in [-2,2]^3 leaves the value unchanged at interior voxels, because
    // the symmetric ±dx offsets cancel: mean of (i+dx) over dx∈[-2,2] is i.
    GridT::Ptr grid = GridT::create(0.0f);
    auto acc = grid->getAccessor();
    for (int i = 0; i <= 8; ++i)
      for (int j = 0; j <= 8; ++j)
        for (int k = 0; k <= 8; ++k)
            acc.setValue(openvdb::Coord(i, j, k), static_cast<float>(i));

    // Build the 125-variable averaging kernel: (v(-2,-2,-2)+...+v(2,2,2))/125.
    std::string kernel = "(";
    bool first = true;
    for (int dx = -2; dx <= 2; ++dx)
      for (int dy = -2; dy <= 2; ++dy)
        for (int dz = -2; dz <= 2; ++dz) {
            if (!first) kernel += "+";
            first = false;
            kernel += "v(" + std::to_string(dx) + "," + std::to_string(dy) +
                      "," + std::to_string(dz) + ")";
        }
    kernel += ")/125.0";

    {
      const std::string tmp = "data/test_wide_in.vdb";
      openvdb::io::File(tmp).write({grid});
      auto args = getArgs("vdb_tool -quiet -read " + tmp +
                          " -forOnValues " + kernel +
                          " -write data/test_wide_out.vdb");
      Tool t(int(args.size()), args.data());
      EXPECT_NO_THROW(t.run());
    }

    GridT::Ptr result;
    {
      openvdb::io::File f("data/test_wide_out.vdb");
      f.open();
      result = openvdb::gridPtrCast<GridT>(f.readGrid(f.beginName().gridName()));
    }
    ASSERT_TRUE(result != nullptr);
    auto racc = result->getConstAccessor();
    // Well-interior voxels (≥2 from every boundary) average back to i.
    for (int i = 2; i <= 6; ++i)
      for (int j = 2; j <= 6; ++j)
        for (int k = 2; k <= 6; ++k) {
            const float got = racc.getValue(openvdb::Coord(i, j, k));
            EXPECT_NEAR(static_cast<float>(i), got, 1e-4f)
                << "at (" << i << "," << j << "," << k << ")";
        }
}// ActionForValuesWideStencil

TEST_F(Test_vdb_tool, ActionForValuesMultiGrid)
{
    // -forValues with multiple grids: use=x,y vdb=0,1 picks the first as
    // output (iterated and written) and the rest as read-only inputs. Each
    // grid is accessible as a center value (bare name) or a relative
    // neighbor (name(dx,dy,dz)).
    using namespace openvdb::vdb_tool;
    using GridT = openvdb::FloatGrid;

    // Build two 5x5x5 grids:
    //   A: A(i,j,k) = i  (so x-derivative kernel sees +/-1 across i)
    //   B: B(i,j,k) = 10 (a constant offset)
    GridT::Ptr A = GridT::create(0.0f);
    GridT::Ptr B = GridT::create(0.0f);
    auto accA = A->getAccessor();
    auto accB = B->getAccessor();
    for (int i = 0; i <= 4; ++i)
      for (int j = 0; j <= 4; ++j)
        for (int k = 0; k <= 4; ++k) {
            accA.setValue(openvdb::Coord(i, j, k), static_cast<float>(i));
            accB.setValue(openvdb::Coord(i, j, k), 10.0f);
        }
    const std::string aPath = "data/test_mg_a.vdb";
    const std::string bPath = "data/test_mg_b.vdb";
    A->setName("A");
    B->setName("B");
    openvdb::io::File(aPath).write({A});
    openvdb::io::File(bPath).write({B});

    // Pointwise sum: out(i,j,k) = a(i,j,k) + b(i,j,k). Note that vdb_tool's
    // "age" convention is most-recently-read = 0, so after reading A then B,
    // age 0 is B and age 1 is A. With `use=a,b vdb=0,1`, name "a" is bound
    // to B (the output grid; written and iterated) and name "b" is bound
    // to A (read-only input). The kernel value is therefore 10 + i.
    {
      auto args = getArgs("vdb_tool -quiet -read " + aPath + " " + bPath +
                          " -forOnValues a+b use=a,b vdb=0,1"
                          " -write vdb=0 data/test_mg_out1.vdb");
      Tool t(int(args.size()), args.data());
      EXPECT_NO_THROW(t.run());
    }
    {
      openvdb::io::File f("data/test_mg_out1.vdb");
      f.open();
      auto baseGrid = f.readGrid(f.beginName().gridName());
      auto result = openvdb::gridPtrCast<GridT>(baseGrid);
      ASSERT_TRUE(result != nullptr);
      auto racc = result->getConstAccessor();
      for (int i = 0; i <= 4; ++i)
        for (int j = 0; j <= 4; ++j)
          for (int k = 0; k <= 4; ++k) {
              const float got = racc.getValue(openvdb::Coord(i, j, k));
              EXPECT_NEAR(static_cast<float>(i) + 10.0f, got, 1e-5f)
                  << "at (" << i << "," << j << "," << k << ")";
          }
    }

    // Cross-grid neighbor read: out(i,j,k) = a(1,0,0) + b(0,0,0).
    // age 0 (= "a") is B (constant 10), age 1 (= "b") is A (= i). So:
    //   a(1,0,0) at coord (i,j,k) reads B(i+1, j, k) = 10 (for i+1 in [0,4]).
    //   b(0,0,0) at coord (i,j,k) reads A(i,   j, k) = i.
    // Result: 10 + i for i in [0,3] (interior). At i=4, a(1,0,0) reads B's
    // background (= 0), so we skip that boundary plane.
    {
      auto args = getArgs("vdb_tool -quiet -read " + aPath + " " + bPath +
                          " -forOnValues a(1,0,0)+b(0,0,0) use=a,b vdb=0,1"
                          " -write vdb=0 data/test_mg_out2.vdb");
      Tool t(int(args.size()), args.data());
      EXPECT_NO_THROW(t.run());
    }
    {
      openvdb::io::File f("data/test_mg_out2.vdb");
      f.open();
      auto baseGrid = f.readGrid(f.beginName().gridName());
      auto result = openvdb::gridPtrCast<GridT>(baseGrid);
      ASSERT_TRUE(result != nullptr);
      auto racc = result->getConstAccessor();
      for (int i = 0; i <= 3; ++i)// only interior x indices
        for (int j = 0; j <= 4; ++j)
          for (int k = 0; k <= 4; ++k) {
              const float got = racc.getValue(openvdb::Coord(i, j, k));
              EXPECT_NEAR(10.0f + static_cast<float>(i), got, 1e-5f)
                  << "at (" << i << "," << j << "," << k << ")";
          }
    }
}// ActionForValuesMultiGrid

TEST_F(Test_vdb_tool, ActionSwitch)
{
    using namespace openvdb::vdb_tool;

    // Captures std::clog while running cmd through a fresh Parser, so the
    // tests can assert on what -eval echoed inside the matched -case body.
    auto runCapture = [](Parser &p, const std::string &cmd) -> std::string {
        auto args = getArgs(cmd);
        std::ostringstream oss;
        auto *old = std::clog.rdbuf(oss.rdbuf());
        try {
            p.parse(int(args.size()), args.data());
            p.run();
        } catch (...) {
            std::clog.rdbuf(old);
            throw;
        }
        std::clog.rdbuf(old);
        return oss.str();
    };

    {// Exact numeric match — only the case whose key equals the selector runs.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet "
          "-switch on=2 "
            "-case key=1 -eval str=hit-1 -end "
            "-case key=2 -eval str=hit-2 -end "
            "-case key=3 -eval str=hit-3 -end "
          "-end");
      EXPECT_EQ(std::string::npos, out.find("hit-1")) << out;
      EXPECT_NE(std::string::npos, out.find("hit-2")) << out;
      EXPECT_EQ(std::string::npos, out.find("hit-3")) << out;
    }

    {// Numeric equivalence: 1.0 selector matches key=1, since both parse as float.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet "
          "-switch on=1.0 "
            "-case key=1 -eval str=numeric-hit -end "
          "-end");
      EXPECT_NE(std::string::npos, out.find("numeric-hit")) << out;
    }

    {// String selector with verbatim string keys.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet "
          "-switch on=sphere "
            "-case key=cube   -eval str=hit-cube   -end "
            "-case key=sphere -eval str=hit-sphere -end "
          "-end");
      EXPECT_EQ(std::string::npos, out.find("hit-cube"))   << out;
      EXPECT_NE(std::string::npos, out.find("hit-sphere")) << out;
    }

    {// '*' catch-all fires only when no prior case matched.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet "
          "-switch on=99 "
            "-case key=1 -eval str=hit-1 -end "
            "-case key=2 -eval str=hit-2 -end "
            "-case key=* -eval str=hit-default -end "
          "-end");
      EXPECT_EQ(std::string::npos, out.find("hit-1"))       << out;
      EXPECT_EQ(std::string::npos, out.find("hit-2"))       << out;
      EXPECT_NE(std::string::npos, out.find("hit-default")) << out;
    }

    {// 'default' keyword is a synonym for '*' (catch-all).
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet "
          "-switch on=99 "
            "-case key=1       -eval str=hit-1 -end "
            "-case key=default -eval str=hit-default -end "
          "-end");
      EXPECT_NE(std::string::npos, out.find("hit-default")) << out;
    }

    {// Catch-all does NOT fire if any earlier case matched.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet "
          "-switch on=1 "
            "-case key=1 -eval str=hit-1 -end "
            "-case key=* -eval str=hit-default -end "
          "-end");
      EXPECT_NE(std::string::npos, out.find("hit-1"))       << out;
      EXPECT_EQ(std::string::npos, out.find("hit-default")) << out;
    }

    {// Per-iteration evaluation: -switch inside -for sees the loop variable
     //  each pass, so different cases fire on different iterations.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet "
          "-for n=0,3 quiet=true "
            "-switch on={$n} "
              "-case key=0 -eval str=iter-zero -end "
              "-case key=1 -eval str=iter-one  -end "
              "-case key=* -eval str=iter-other -end "
            "-end "
          "-end");
      EXPECT_NE(std::string::npos, out.find("iter-zero"))  << out;
      EXPECT_NE(std::string::npos, out.find("iter-one"))   << out;
      EXPECT_NE(std::string::npos, out.find("iter-other")) << out;
    }

    {// Nested -switch inside a matched -case: only the inner case for the
     //  inner selector runs.
      Parser p({});
      p.finalize();
      const std::string out = runCapture(p, "vdb_tool -quiet "
          "-switch on=outer "
            "-case key=outer "
              "-switch on=inner "
                "-case key=inner -eval str=nested-hit -end "
                "-case key=*     -eval str=nested-miss -end "
              "-end "
            "-end "
          "-end");
      EXPECT_NE(std::string::npos, out.find("nested-hit"))  << out;
      EXPECT_EQ(std::string::npos, out.find("nested-miss")) << out;
    }

    {// -case outside any -switch is a hard error.
      Parser p({});
      p.finalize();
      EXPECT_THROW(runCapture(p, "vdb_tool -case key=1 -end"), std::exception);
    }
}// ActionSwitch

#ifdef VDB_TOOL_USE_AX
TEST_F(Test_vdb_tool, ActionAX)
{
    // The optional -ax action runs an OpenVDB AX snippet over the selected
    // grids, modifying them in place. AX addresses grids by name (@gridname),
    // so the grid is named "test" and the kernel references @test. Compiled
    // only when VDB_TOOL_USE_AX is enabled (requires openvdb_ax + LLVM).
    using namespace openvdb::vdb_tool;
    using GridT = openvdb::FloatGrid;

    // 5x5x5 grid where voxel (i,j,k) stores i, named "test" so @test binds it.
    auto makeInput = [](const std::string& path) {
        GridT::Ptr grid = GridT::create(0.0f);
        grid->setName("test");
        auto acc = grid->getAccessor();
        for (int i = 0; i <= 4; ++i)
          for (int j = 0; j <= 4; ++j)
            for (int k = 0; k <= 4; ++k)
                acc.setValue(openvdb::Coord(i, j, k), static_cast<float>(i));
        openvdb::io::File(path).write({grid});
    };
    auto readResult = [](const std::string& path) {
        openvdb::io::File f(path);
        f.open();
        return openvdb::gridPtrCast<GridT>(f.readGrid(f.beginName().gridName()));
    };

    // 1. Additive kernel: @test += 1  =>  every voxel becomes i+1.
    {
      makeInput("data/test_ax_in.vdb");
      auto args = getArgs("vdb_tool -quiet -read data/test_ax_in.vdb"
                          " -ax f@test+=1.0f; -write data/test_ax_out.vdb");
      Tool tool(int(args.size()), args.data());
      EXPECT_NO_THROW(tool.run());
      auto result = readResult("data/test_ax_out.vdb");
      ASSERT_TRUE(result != nullptr);
      auto racc = result->getConstAccessor();
      for (int i = 0; i <= 4; ++i)
        for (int j = 0; j <= 4; ++j)
          for (int k = 0; k <= 4; ++k)
              EXPECT_NEAR(static_cast<float>(i) + 1.0f,
                          racc.getValue(openvdb::Coord(i, j, k)), 1e-5f);
    }

    // 2. Multiplicative kernel: @test = @test * 2  =>  every voxel becomes 2*i.
    {
      makeInput("data/test_ax_in.vdb");
      auto args = getArgs("vdb_tool -quiet -read data/test_ax_in.vdb"
                          " -ax f@test=f@test*2.0f; -write data/test_ax_out.vdb");
      Tool tool(int(args.size()), args.data());
      EXPECT_NO_THROW(tool.run());
      auto result = readResult("data/test_ax_out.vdb");
      ASSERT_TRUE(result != nullptr);
      auto racc = result->getConstAccessor();
      for (int i = 0; i <= 4; ++i)
          EXPECT_NEAR(2.0f * static_cast<float>(i),
                      racc.getValue(openvdb::Coord(i, 0, 0)), 1e-5f);
    }

    // 3. Invalid AX is a non-fatal, recoverable warning (default mode): the
    //    run completes without throwing and leaves the grid untouched.
    {
      makeInput("data/test_ax_in.vdb");
      auto args = getArgs("vdb_tool -quiet -read data/test_ax_in.vdb"
                          " -ax this_is_not_valid_ax@@@ -write data/test_ax_out.vdb");
      Tool tool(int(args.size()), args.data());
      EXPECT_NO_THROW(tool.run());
      auto result = readResult("data/test_ax_out.vdb");
      ASSERT_TRUE(result != nullptr);
      auto racc = result->getConstAccessor();
      // unchanged: voxel (i,*,*) still == i
      for (int i = 0; i <= 4; ++i)
          EXPECT_NEAR(static_cast<float>(i),
                      racc.getValue(openvdb::Coord(i, 0, 0)), 1e-5f);
    }

    // 4. keep=true runs AX on a deep copy: the ORIGINAL grid is left intact
    //    and the modified copy is pushed onto the stack. Write vdb=0 (copy)
    //    and vdb=1 (original) to separate files and verify each.
    {
      makeInput("data/test_ax_in.vdb");
      // keep=true on the first -write so it doesn't consume the copy, leaving
      // both grids on the stack for the second write.
      auto args = getArgs("vdb_tool -quiet -read data/test_ax_in.vdb"
                          " -ax f@test+=1.0f; keep=true"
                          " -write vdb=0 keep=true data/test_ax_copy.vdb"
                          " -write vdb=1 data/test_ax_orig.vdb");
      Tool tool(int(args.size()), args.data());
      EXPECT_NO_THROW(tool.run());
      auto copy = readResult("data/test_ax_copy.vdb");
      auto orig = readResult("data/test_ax_orig.vdb");
      ASSERT_TRUE(copy != nullptr);
      ASSERT_TRUE(orig != nullptr);
      auto cacc = copy->getConstAccessor();
      auto oacc = orig->getConstAccessor();
      for (int i = 0; i <= 4; ++i) {
          EXPECT_NEAR(static_cast<float>(i) + 1.0f,
                      cacc.getValue(openvdb::Coord(i, 0, 0)), 1e-5f);  // copy: i+1
          EXPECT_NEAR(static_cast<float>(i),
                      oacc.getValue(openvdb::Coord(i, 0, 0)), 1e-5f);  // original: i
      }
    }

    // 5. bindings=: the kernel is written against a generic name "@x" but is
    //    retargeted to the grid actually named "test" via bindings=x:test.
    {
      makeInput("data/test_ax_in.vdb");
      auto args = getArgs("vdb_tool -quiet -read data/test_ax_in.vdb"
                          " -ax f@x+=1.0f; bindings=x:test"
                          " -write data/test_ax_out.vdb");
      Tool tool(int(args.size()), args.data());
      EXPECT_NO_THROW(tool.run());
      auto result = readResult("data/test_ax_out.vdb");
      ASSERT_TRUE(result != nullptr);
      auto racc = result->getConstAccessor();
      for (int i = 0; i <= 4; ++i)
          EXPECT_NEAR(static_cast<float>(i) + 1.0f,
                      racc.getValue(openvdb::Coord(i, 0, 0)), 1e-5f);
    }

    // 6. file=: the AX code is read from a file rather than the code= option.
    {
      makeInput("data/test_ax_in.vdb");
      { std::ofstream f("data/test_ax_prog.ax"); f << "f@test = f@test * 3.0f;\n"; }
      auto args = getArgs("vdb_tool -quiet -read data/test_ax_in.vdb"
                          " -ax file=data/test_ax_prog.ax"
                          " -write data/test_ax_out.vdb");
      Tool tool(int(args.size()), args.data());
      EXPECT_NO_THROW(tool.run());
      auto result = readResult("data/test_ax_out.vdb");
      ASSERT_TRUE(result != nullptr);
      auto racc = result->getConstAccessor();
      for (int i = 0; i <= 4; ++i)
          EXPECT_NEAR(3.0f * static_cast<float>(i),
                      racc.getValue(openvdb::Coord(i, 0, 0)), 1e-5f);
    }
}// ActionAX
#endif// VDB_TOOL_USE_AX

TEST_F(Test_vdb_tool, Memory)
{
    using namespace openvdb::vdb_tool;
    Memory mem;
    EXPECT_EQ(std::to_string(2.718281828459), mem.get("e"));
    EXPECT_EQ(std::to_string(openvdb::math::pi<float>()), mem.get("pi"));
    EXPECT_EQ(0, mem.size());
    EXPECT_FALSE(mem.isSet("a"));
    mem.set("a", 1.4f);
    EXPECT_TRUE(mem.isSet("a"));
    EXPECT_EQ(std::to_string(1.4f), mem.get("a"));
    EXPECT_EQ(1, mem.size());
    mem.clear();
    EXPECT_EQ(std::to_string(2.718281828459), mem.get("e"));
    EXPECT_EQ(std::to_string(openvdb::math::pi<float>()), mem.get("pi"));
    EXPECT_EQ(0, mem.size());
    EXPECT_FALSE(mem.isSet("a"));
}

TEST_F(Test_vdb_tool, Stack)
{
    using namespace openvdb::vdb_tool;
    Stack s;
    EXPECT_EQ(0, s.depth());
    EXPECT_TRUE(s.empty());
    s.push("foo");
    EXPECT_EQ(1, s.depth());
    EXPECT_FALSE(s.empty());
    EXPECT_EQ("foo", s.pop());
    s.push("foo");
    s.push("bar");
    EXPECT_EQ(2, s.depth());
    EXPECT_FALSE(s.empty());
    s.drop();
    EXPECT_EQ(1, s.depth());
    EXPECT_EQ("foo", s.top());
    EXPECT_EQ("foo", s.peek());
    s.top() = "bar";
    EXPECT_EQ("bar", s.top());
    EXPECT_EQ("bar", s.peek());
    s.dup();
    EXPECT_EQ(2, s.depth());
    EXPECT_EQ(Stack({"bar", "bar"}), s);
    s.top() = "foo";
    EXPECT_EQ(Stack({"bar", "foo"}), s);
    s.swap();
    EXPECT_EQ(Stack({"foo", "bar"}), s);
    s.nip();
    EXPECT_EQ(Stack({"bar"}), s);
    s.push("foo");
    s.push("bla");
    EXPECT_EQ(Stack({"bar", "foo", "bla"}), s);
    s.scrape();
    EXPECT_EQ(Stack({"bla"}), s);
    s.push("foo");
    s.push("bar");
    EXPECT_EQ(Stack({"bla", "foo", "bar"}), s);
    s.over();
    EXPECT_EQ(Stack({"bla", "foo", "bar", "foo"}), s);
    s.top()="bob";
    EXPECT_EQ(Stack({"bla", "foo", "bar", "bob"}), s);
    s.rot();
    EXPECT_EQ(Stack({"bla", "bar", "bob", "foo"}), s);
    s.tuck();
    EXPECT_EQ(Stack({"bla", "foo", "bar", "bob"}), s);
    std::stringstream ss;
    s.print(ss);
    EXPECT_EQ(std::string("bla,foo,bar,bob"), ss.str());

    {// throw paths documented in Parser.h
      Stack t;
      EXPECT_THROW(t.pop(),    std::invalid_argument);
      EXPECT_THROW(t.drop(),   std::invalid_argument);
      EXPECT_THROW(t.top(),    std::invalid_argument);
      EXPECT_THROW(t.peek(),   std::invalid_argument);
      EXPECT_THROW(t.dup(),    std::invalid_argument);
      EXPECT_THROW(t.scrape(), std::invalid_argument);
      t.push("a");
      EXPECT_THROW(t.swap(),   std::invalid_argument); // size < 2
      EXPECT_THROW(t.nip(),    std::invalid_argument); // size < 2
      EXPECT_THROW(t.over(),   std::invalid_argument); // size < 2
      t.push("b");
      EXPECT_THROW(t.rot(),    std::invalid_argument); // size < 3
      EXPECT_THROW(t.tuck(),   std::invalid_argument); // size < 3
    }
}// Stack

TEST_F(Test_vdb_tool, Processor)
{
    using namespace openvdb::vdb_tool;
    Processor proc;

    // test set and get, i.e. @ and $
    EXPECT_THROW({proc("{$file}");}, std::invalid_argument);
    EXPECT_THROW({proc("{dup}");},   std::invalid_argument);
    EXPECT_THROW({proc("{drop}");},  std::invalid_argument);
    EXPECT_THROW({proc("{swap}");},  std::invalid_argument);

    EXPECT_EQ(0, proc.memory().size());
    EXPECT_EQ(std::to_string(openvdb::math::pi<float>()), proc("{$pi}"));
    EXPECT_EQ(std::to_string(openvdb::math::pi<float>()), proc("{pi:get}"));
    EXPECT_EQ(std::to_string(2.718281828459), proc("{$e}"));
    EXPECT_TRUE(proc("{path/base_0123.ext:@file}").empty());
    EXPECT_EQ("path/base_0123.ext", proc("{$file}"));
    EXPECT_TRUE(proc("{1:@G}").empty());
    EXPECT_EQ("1", proc("{$G}"));
    EXPECT_TRUE(proc("{$file:upper:@file2}").empty());
    EXPECT_EQ("PATH/BASE_0123.EXT", proc("{$file2}"));
    EXPECT_TRUE(proc("{$G:1000:+:@F}").empty());
    EXPECT_EQ("1001", proc("{$F}"));
    EXPECT_TRUE(proc("{0.1:@x:0.2:@y}").empty());
    EXPECT_EQ("0.1", proc("{$x}"));
    EXPECT_EQ("0.2", proc("{$y}"));
    EXPECT_TRUE(proc("{1:$G:+:@G}").empty());
    EXPECT_EQ("2", proc("{$G}"));
    EXPECT_TRUE(proc("{$G:++:@G}").empty());
    EXPECT_EQ("3", proc("{$G}"));
    EXPECT_EQ(6, proc.memory().size());

    // test file-name methods
    EXPECT_EQ("path", proc("{$file:path}"));
    EXPECT_EQ("base_0123.ext", proc("{$file:file}"));
    EXPECT_EQ("base_0123", proc("{$file:name}"));
    EXPECT_EQ("base_", proc("{$file:base}"));
    EXPECT_EQ("0123", proc("{$file:number}"));
    EXPECT_EQ("ext", proc("{$file:ext}"));

    EXPECT_EQ("6", proc("{5:1:+}"));
    EXPECT_EQ(std::to_string(6.0f), proc("{5.0:1:+}"));
    EXPECT_EQ(std::to_string(6.2f), proc("{5.0:1.2:+}"));

    EXPECT_EQ("4", proc("{5:1:-}"));
    EXPECT_EQ(std::to_string(4.0f), proc("{5.0:1:-}"));
    EXPECT_EQ(std::to_string(3.8f), proc("{5.0:1.2:-}"));

    EXPECT_EQ("10", proc("{5:2:*}"));
    EXPECT_EQ(std::to_string(10.0f), proc("{5.0:2:*}"));
    EXPECT_EQ(std::to_string(6.0f), proc("{5.0:1.2:*}"));

    EXPECT_EQ("5", proc("{10:2:/}"));
    EXPECT_EQ("0", proc("{2:10:/}"));
    EXPECT_EQ(std::to_string(5.0f), proc("{10.0:2.0:/}"));
    EXPECT_EQ(std::to_string(0.2f), proc("{2.0:10.0:/}"));

    EXPECT_EQ("6", proc("{5:++}"));
    EXPECT_EQ(std::to_string(6.2f), proc("{5.2:++}"));

    EXPECT_EQ("4", proc("{5:--}"));
    EXPECT_EQ(std::to_string(4.2f), proc("{5.2:--}"));

    EXPECT_EQ("0", proc("{5:2:==}"));
    EXPECT_EQ("0", proc("{5.0:2.0:==}"));
    EXPECT_EQ("1", proc("{5:5:==}"));
    EXPECT_EQ("1", proc("{5.0:5.0:==}"));
    EXPECT_EQ("0", proc("{foo:bar:==}"));
    EXPECT_EQ("1", proc("{foo:foo:==}"));

    EXPECT_EQ("1", proc("{5:2:!=}"));
    EXPECT_EQ("1", proc("{5.0:2.0:!=}"));
    EXPECT_EQ("0", proc("{5:5:!=}"));
    EXPECT_EQ("0", proc("{5.0:5.0:!=}"));
    EXPECT_EQ("1", proc("{foo:bar:!=}"));
    EXPECT_EQ("0", proc("{foo:foo:!=}"));

    EXPECT_EQ("0", proc("{5:2:<=}"));
    EXPECT_EQ("0", proc("{5.0:2.0:<=}"));
    EXPECT_EQ("0", proc("{foo:bar:<=}"));
    EXPECT_EQ("1", proc("{2:5:<=}"));
    EXPECT_EQ("1", proc("{2.0:5.0:<=}"));
    EXPECT_EQ("1", proc("{bar:foo:<=}"));
    EXPECT_EQ("1", proc("{5:5:<=}"));
    EXPECT_EQ("1", proc("{5.0:5.0:<=}"));
    EXPECT_EQ("1", proc("{foo:foo:<=}"));

    EXPECT_EQ("1", proc("{5:2:>=}"));
    EXPECT_EQ("1", proc("{5.0:2.0:>=}"));
    EXPECT_EQ("1", proc("{foo:bar:>=}"));
    EXPECT_EQ("0", proc("{2:5:>=}"));
    EXPECT_EQ("0", proc("{2.0:5.0:>=}"));
    EXPECT_EQ("0", proc("{bar:foo:>=}"));
    EXPECT_EQ("1", proc("{5:5:>=}"));
    EXPECT_EQ("1", proc("{5.0:5.0:>=}"));
    EXPECT_EQ("1", proc("{foo:foo:>=}"));

    EXPECT_EQ("1", proc("{5:2:>}"));
    EXPECT_EQ("1", proc("{5.0:2.0:>}"));
    EXPECT_EQ("1", proc("{foo:bar:>}"));
    EXPECT_EQ("0", proc("{2:5:>}"));
    EXPECT_EQ("0", proc("{2.0:5.0:>}"));
    EXPECT_EQ("0", proc("{bar:foo:>}"));
    EXPECT_EQ("0", proc("{5:5:>}"));
    EXPECT_EQ("0", proc("{5.0:5.0:>}"));
    EXPECT_EQ("0", proc("{foo:foo:>}"));

    EXPECT_EQ("0", proc("{5:2:<}"));
    EXPECT_EQ("0", proc("{5.0:2.0:<}"));
    EXPECT_EQ("0", proc("{foo:bar:<}"));
    EXPECT_EQ("1", proc("{2:5:<}"));
    EXPECT_EQ("1", proc("{2.0:5.0:<}"));
    EXPECT_EQ("1", proc("{bar:foo:<}"));
    EXPECT_EQ("0", proc("{5:5:<}"));
    EXPECT_EQ("0", proc("{5.0:5.0:<}"));
    EXPECT_EQ("0", proc("{foo:foo:<}"));

    EXPECT_EQ("1", proc("{0:!}"));
    EXPECT_EQ("0", proc("{1:!}"));
    EXPECT_EQ("1", proc("{false:!}"));
    EXPECT_EQ("0", proc("{true:!}"));

    EXPECT_EQ("1", proc("{0:1:|}"));
    EXPECT_EQ("1", proc("{1:0:|}"));
    EXPECT_EQ("1", proc("{1:1:|}"));
    EXPECT_EQ("0", proc("{0:0:|}"));
    EXPECT_EQ("1", proc("{false:true:|}"));
    EXPECT_EQ("0", proc("{false:false:|}"));

    EXPECT_EQ("0", proc("{0:1:&}"));
    EXPECT_EQ("0", proc("{1:0:&}"));
    EXPECT_EQ("1", proc("{1:1:&}"));
    EXPECT_EQ("0", proc("{0:0:&}"));
    EXPECT_EQ("0", proc("{false:true:&}"));
    EXPECT_EQ("0", proc("{false:false:&}"));

    EXPECT_EQ("1", proc("{1:abs}"));
    EXPECT_EQ("1", proc("{-1:abs}"));
    EXPECT_EQ(std::to_string(1.2f), proc("{1.2:abs}"));
    EXPECT_EQ(std::to_string(1.2f), proc("{-1.2:abs}"));

    EXPECT_EQ(std::to_string(1.0f), proc("{1:ceil}"));
    EXPECT_EQ(std::to_string(2.0f), proc("{1.2:ceil}"));
    EXPECT_EQ(std::to_string(-1.0f), proc("{-1.2:ceil}"));

    EXPECT_EQ(std::to_string(1.0f), proc("{1:floor}"));
    EXPECT_EQ(std::to_string(1.0f), proc("{1.2:floor}"));
    EXPECT_EQ(std::to_string(-2.0f), proc("{-1.2:floor}"));

    EXPECT_EQ("4", proc("{2:pow2}"));
    EXPECT_EQ(std::to_string(4.0f), proc("{2.0:pow2}"));

    EXPECT_EQ("8", proc("{2:pow3}"));
    EXPECT_EQ(std::to_string(8.0f), proc("{2.0:pow3}"));

    EXPECT_EQ("9", proc("{3:2:pow}"));
    EXPECT_EQ(std::to_string(9.0f), proc("{3.0:2.0:pow}"));

    EXPECT_EQ("2", proc("{3:2:min}"));
    EXPECT_EQ("-2", proc("{3:-2:min}"));
    EXPECT_EQ(std::to_string(2.0f), proc("{3.0:2.0:min}"));
    EXPECT_EQ(std::to_string(-2.0f), proc("{3.0:-2.0:min}"));

    EXPECT_EQ("3", proc("{3:2:max}"));
    EXPECT_EQ("3", proc("{3:-2:max}"));
    EXPECT_EQ(std::to_string(3.0f), proc("{3.0:2.0:max}"));
    EXPECT_EQ(std::to_string(2.0f), proc("{-3.0:2.0:max}"));

    EXPECT_EQ("-3", proc("{3:neg}"));
    EXPECT_EQ("3", proc("{-3:neg}"));
    EXPECT_EQ(std::to_string(-3.0f), proc("{3.0:neg}"));
    EXPECT_EQ(std::to_string(3.0f), proc("{-3.0:neg}"));

    EXPECT_EQ(std::to_string(sin(2.0f)), proc("{2:sin}"));
    EXPECT_EQ(std::to_string(sin(2.0f)), proc("{2.0:sin}"));

    EXPECT_EQ(std::to_string(cos(2.0f)), proc("{2:cos}"));
    EXPECT_EQ(std::to_string(cos(2.0f)), proc("{2.0:cos}"));

    EXPECT_EQ(std::to_string(tan(2.0f)), proc("{2:tan}"));
    EXPECT_EQ(std::to_string(tan(2.0f)), proc("{2.0:tan}"));

    // asin(2)/acos(2) are domain errors; libm does not guarantee the sign bit of the
    // resulting NaN, so strip a leading '-' before comparing (e.g. "-nan" vs "nan").
    auto stripNegNan = [](std::string s) { return s == "-nan" ? s.substr(1) : s; };
    EXPECT_EQ(stripNegNan(std::to_string(asin(2.0f))), stripNegNan(proc("{2:asin}")));
    EXPECT_EQ(stripNegNan(std::to_string(asin(2.0f))), stripNegNan(proc("{2.0:asin}")));

    EXPECT_EQ(stripNegNan(std::to_string(acos(2.0f))), stripNegNan(proc("{2:acos}")));
    EXPECT_EQ(stripNegNan(std::to_string(acos(2.0f))), stripNegNan(proc("{2.0:acos}")));

    EXPECT_EQ(std::to_string(atan(2.0f)), proc("{2:atan}"));
    EXPECT_EQ(std::to_string(atan(2.0f)), proc("{2.0:atan}"));

    EXPECT_NEAR(openvdb::math::pi<float>(), strToFloat(proc("{180.0:d2r}")), 1e-4);
    EXPECT_NEAR(180.0f, strToFloat(proc("{$pi:r2d}")), 1e-4);

    EXPECT_EQ(std::to_string(1.0f/2.0f), proc("{2:inv}"));
    EXPECT_EQ(std::to_string(1.0f), proc("{1.0:inv}"));
    EXPECT_EQ(std::to_string(1.0f/1.2f), proc("{1.2:inv}"));

    EXPECT_EQ(std::to_string(exp(1.2f)), proc("{1.2:exp}"));
    EXPECT_EQ(std::to_string(log(1.2f)), proc("{1.2:ln}"));
    EXPECT_EQ(std::to_string(log10(1.2f)), proc("{1.2:log}"));
    EXPECT_EQ(std::to_string(sqrt(1.2f)), proc("{1.2:sqrt}"));
    EXPECT_EQ("1", proc("{1:to_int}"));
    EXPECT_EQ("1", proc("{1.2:to_int}"));
    EXPECT_EQ(std::to_string(1.0f), proc("{1:to_float}"));
    EXPECT_EQ(std::to_string(1.2f), proc("{1.2:to_float}"));

    EXPECT_EQ("abcde012", proc("{AbCdE012:lower}"));
    EXPECT_EQ("ABCDE012", proc("{AbCdE012:upper}"));

    EXPECT_EQ("1", proc("{1:dup:==}"));
    EXPECT_EQ("2", proc("{1:2:nip}"));
    EXPECT_EQ("1", proc("{1:2:drop}"));
    EXPECT_EQ(std::to_string(0.5f), proc("{1.0:2.0:/}"));
    EXPECT_EQ(std::to_string(2.0f), proc("{1.0:2.0:swap:/}"));
    EXPECT_EQ(std::to_string(2.0f/1.0f+1.0f), proc("{1.0:2.0:over:/:+}"));

    EXPECT_EQ(std::to_string(2.0f/3.0f+1.0f), proc("{1.0:2.0:3.0:/:+}"));
    EXPECT_EQ(std::to_string(3.0f/1.0f+2.0f), proc("{1.0:2.0:3.0:rot:/:+}"));// rot(1 2 3) = 2 3 1
    EXPECT_EQ(std::to_string(1.0f/2.0f+3.0f), proc("{1.0:2.0:3.0:tuck:/:+}"));// tuck(1 2 3) = 3 1 2

    EXPECT_EQ("123", proc("{123:0:pad0}"));
    EXPECT_EQ("123", proc("{123:1:pad0}"));
    EXPECT_EQ("123", proc("{123:2:pad0}"));
    EXPECT_EQ("123", proc("{123:3:pad0}"));
    EXPECT_EQ("0123", proc("{123:4:pad0}"));
    EXPECT_EQ("00123", proc("{123:5:pad0}"));
    EXPECT_EQ("000123", proc("{123:6:pad0}"));

    EXPECT_EQ("0", proc("{depth}"));
    EXPECT_EQ("1", proc("{0:depth:scrape}"));
    EXPECT_EQ("2", proc("{0:1:depth:scrape}"));
    EXPECT_EQ("3", proc("{0:1:2:depth:scrape}"));
    EXPECT_EQ("4", proc("{0:1:2:3:depth:scrape}"));
    EXPECT_EQ("4", proc("{0:1:2:3:clear:4}"));
    EXPECT_EQ("4", proc("{0:1:2:3:depth:@size:clear:$size}"));

    EXPECT_EQ("0", proc("{e:is_set}"));
    EXPECT_EQ("0", proc("{pi:is_set}"));
    EXPECT_EQ("0", proc("{foo:is_set}"));
    EXPECT_EQ("1", proc("{8:@bar:bar:is_set}"));

    EXPECT_EQ(std::to_string(sqrt(0.1f*0.1f + 0.2f*0.2f)), proc("{$x:pow2:$y:pow2:+:sqrt}"));

    EXPECT_EQ("4",proc("{1:2:<:if(1:3:+)}"));
    EXPECT_EQ("",proc("{1:2:>:if(1:3:+)}"));
    EXPECT_EQ("1",proc("{5:@a:1:2:<:if(1:@a):$a}"));
    EXPECT_EQ("5",proc("{5:@a:1:2:>:if(1:@a):$a}"));

    EXPECT_EQ("4",proc("{1:2:<:if(1:3:+?2:2:-)}"));
    EXPECT_EQ("0",proc("{1:2:>:if(1:3:+?2:2:-)}"));
    EXPECT_EQ("1",proc("{1:2:<:if(1:@a?2:@a):$a}"));
    EXPECT_EQ("2",proc("{1:2:>:if(1:@a?2:@a):$a}"));
    EXPECT_EQ(std::to_string(sqrt(4+16)),proc("{$pi:2:>:if(2:pow2:4:pow2:+:sqrt?2:sin)}"));
    EXPECT_EQ(std::to_string(sin(2)),proc("{$pi:2:<:if(2:pow2:4:pow2:+:sqrt?2:sin)}"));

    EXPECT_EQ("a", proc("{1:switch(1:a?2:b?3:c)}"));
    EXPECT_EQ("b", proc("{2:switch(1:a?2:b?3:c)}"));
    EXPECT_EQ("c", proc("{3:switch(1:a?2:b?3:c)}"));
    //EXPECT_THROW({proc("{0:switch(1:a?2:b?3:c)}");}, std::invalid_argument);
    //EXPECT_THROW({proc("{4:switch(1:a?2:b?3:c)}");}, std::invalid_argument);
    EXPECT_EQ("SUPER", proc("{1:switch(1:super:upper?2:1:2:+?3:$pi)}"));
    EXPECT_EQ("3", proc("{2:switch(1:super:upper?2:1:2:+?3:$pi)}"));
    EXPECT_EQ(std::to_string(openvdb::math::pi<float>()), proc("{3:switch(1:super:upper?2:1:2:+?3:$pi)}"));

    EXPECT_EQ("a", proc("{a:squash}"));
    EXPECT_EQ("a,b,c,d", proc("{a:b:c:d:squash}"));

    EXPECT_EQ("1", proc("{a:length}"));
    EXPECT_EQ("3", proc("{foo:length}"));
    EXPECT_EQ("7", proc("{foo bar:length}"));

    EXPECT_EQ("foobar", proc("{foo:bar:append}"));
    EXPECT_EQ("foo,bar", proc("{foo:,:append:bar:append}"));

    EXPECT_EQ("3", proc("{1,2,3:,:tokenize:depth:scrape}"));
    EXPECT_EQ("5", proc("{1,2,3:,:tokenize:+:*}"));

    // find two real roots of a quadratic polynomial
    EXPECT_EQ("0.683375,7.316625", proc("{1:@a:-8:@b:5:@c:$b:pow2:4:$a:*:$c:*:-:@c:-2:$a:*:@a:$c:0:==:if($b:$a:/):$c:0:>:if($c:sqrt:dup:$b:+:$a:/:$b:rot:-:$a:/):squash}"));

    EXPECT_EQ("foo bar bla", proc("{foo_bar_bla:_: :replace}"));
    EXPECT_EQ("foo_bar_bla", proc("{foo bar bla: :_:replace}"));
    EXPECT_EQ("a b c d", proc("{a,b,c,d:,: :replace}"));
    EXPECT_EQ("a,b,c,d", proc("{a_b_c_d:_:,:replace}"));
    EXPECT_EQ("a,b,c,d", proc("{a b c d: :,:replace}"));
    EXPECT_EQ("a b c d", proc("{a:b:c:d:squash:,: :replace}"));

    EXPECT_EQ("_bar", proc("{foo_bar:foo:erase}"));
    EXPECT_EQ("f_bar", proc("{foo_bar:o:erase}"));
    EXPECT_EQ("foobar", proc("{foo bar: :erase}"));
}// Processor

TEST_F(Test_vdb_tool, ToolParser)
{
    using namespace openvdb::vdb_tool;
    int alpha = 0, alpha_sum = 0;
    float beta = 0.0f, beta_sum = 0.0f;
    std::string path, base, ext;

    Parser p({{"alpha", "64", "", ""}, {"beta", "4.56", "", ""}});
    p.addAction({"process_a", "a"}, "docs",
              {{"alpha", "", "", ""},{"beta", "", "", ""}},
               [&](){p.setDefaults();},
               [&](){alpha = p.get<int>("alpha");
                     beta  = p.get<float>("beta");}
               );
    p.addAction({"process_b", "b"}, "docs",
              {{"alpha", "", "", ""},{"beta", "", "", ""}},
               [&](){p.setDefaults();},
               [&](){alpha_sum += p.get<int>("alpha");
                     beta_sum  += p.get<float>("beta");}
               );
    p.addAction({"process_c", "c"}, "docs",
              {{"alpha", "", "", ""},{"beta", "", "", ""},{"gamma", "", "", ""}},
               [&](){p.setDefaults();},
               [&](){path += (path.empty()?"":",") + p.getStr("alpha");
                     base += (base.empty()?"":",") + p.getStr("beta");
                     ext  += (ext.empty() ?"":",") + p.getStr("gamma");}
               );
    p.finalize();

    auto args = getArgs("vdb_tool -quiet -process_a alpha=128 -for v=0.1,0.4,0.1 -b alpha={$#v:++} beta={$v} -end");
    p.parse(int(args.size()), args.data());
    EXPECT_EQ(0, alpha);
    EXPECT_EQ(0.0f, beta);
    EXPECT_EQ(0, alpha_sum);
    EXPECT_EQ(0.0f, beta_sum);
    p.run();
    EXPECT_EQ(128, alpha);// defined explicitly
    EXPECT_EQ(4.56f, beta);// default value
    EXPECT_EQ(1 + 2 + 3, alpha_sum);// derived from loop
    EXPECT_EQ(0.1f + 0.2f + 0.3f, beta_sum);// derived from loop

    args = getArgs("vdb_tool -quiet -each file=path1/base1.ext1,path2/base2.ext2 -c alpha={$file:path} beta={$file:name} gamma={$file:ext} -end");
    p.parse(int(args.size()), args.data());
    p.run();
    EXPECT_EQ(path, "path1,path2");
    EXPECT_EQ(base, "base1,base2");
    EXPECT_EQ(ext,  "ext1,ext2");
}// ToolParser

TEST_F(Test_vdb_tool, ToolBasic)
{
    using namespace openvdb::vdb_tool;

    EXPECT_TRUE(fileExists("data"));
    std::remove("data/sphere.ply");
    std::remove("data/config.txt");

    EXPECT_FALSE(fileExists("data/sphere.ply"));
    EXPECT_FALSE(fileExists("data/config.txt"));

    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere r=1.1 -ls2mesh -write data/sphere.ply data/config.txt");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    });

    EXPECT_TRUE(fileExists("data/sphere.ply"));
    EXPECT_TRUE(fileExists("data/config.txt"));
}// ToolBasic

TEST_F(Test_vdb_tool, Counter)
{
    using namespace openvdb::vdb_tool;

    EXPECT_TRUE(fileExists("data"));
    std::remove("data/sphere_1.ply");
    std::remove("data/config_2.txt");

    EXPECT_FALSE(fileExists("data/sphere_1.ply"));
    EXPECT_FALSE(fileExists("data/config_2.txt"));

    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -eval {1:@G} -sphere r=1.1 -ls2mesh -write data/sphere_{$G}.ply data/config_{$G:++}.txt");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    });

    EXPECT_TRUE(fileExists("data/sphere_1.ply"));
    EXPECT_TRUE(fileExists("data/config_2.txt"));
}// Counter

TEST_F(Test_vdb_tool, ToolForLoop)
{
    using namespace openvdb::vdb_tool;

    std::remove("data/config.txt");
    EXPECT_FALSE(fileExists("data/config.txt"));
    for (int i=0; i<4; ++i) {
      const std::string name("data/sphere_"+std::to_string(i)+".ply");
      std::remove(name.c_str());
      EXPECT_FALSE(fileExists(name));
    }

    // test single for-loop
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -for i=0,3 -sphere r=1.{$i} dim=128 name=sphere_{$i} -ls2mesh -write data/sphere_{$#i:++}.ply -end");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    });

    for (int i=1; i<4; ++i) EXPECT_TRUE(fileExists("data/sphere_"+std::to_string(i)+".ply"));

    // test two nested for-loops
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -for v=0.1,0.3,0.1 -each s=sphere_1,sphere_3 -read ./data/{$s}.ply -mesh2ls voxel={$v} -end -end -write data/test.vdb");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    });

    EXPECT_TRUE(fileExists("data/test.vdb"));
}// ToolForLoop

TEST_F(Test_vdb_tool, ToolFilesLoop)
{
    using namespace openvdb::vdb_tool;
    auto myRemove = [](const std::string &file){
      std::remove(file.c_str());
      EXPECT_FALSE(fileExists(file));
    };

    // test single for-loop
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -for i=0,3 -sphere r=1.{$i} dim=128 name=sphere_{$i} -write data/sphere_{$#i}.vdb -end");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    });

    for (int i=0; i<3; ++i) EXPECT_TRUE(fileExists("data/sphere_"+std::to_string(i)+".vdb"));

    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -files path=data include=sphere_ ext=vdb min=8 -read {$file} -ls2mesh -write {$file:path}/{$file:name}.obj -end");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    });

    for (int i=0; i<3; ++i) {
      EXPECT_TRUE(fileExists("data/sphere_"+std::to_string(i)+".obj"));
      myRemove("data/sphere_"+std::to_string(i)+".vdb");
      myRemove("data/sphere_"+std::to_string(i)+".obj");
    }
}// ToolFilesLoop

TEST_F(Test_vdb_tool, ToolError)
{
    using namespace openvdb::vdb_tool;

    EXPECT_TRUE(fileExists("data"));
    std::remove("data/sphere.ply");
    std::remove("data/config.txt");

    EXPECT_FALSE(fileExists("data/sphere.ply"));
    EXPECT_FALSE(fileExists("data/config.txt"));

    EXPECT_THROW({
      auto args = getArgs("vdb_tool -sphere bla=3 -ls2mesh -write data/sphere.ply data/config.txt -quiet");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    }, std::invalid_argument);

    EXPECT_FALSE(fileExists("data/sphere.ply"));
    EXPECT_FALSE(fileExists("data/config.txt"));
}

TEST_F(Test_vdb_tool, ToolKeep)
{
    using namespace openvdb::vdb_tool;

    EXPECT_TRUE(fileExists("data"));
    std::remove("data/sphere.vdb");
    std::remove("data/sphere.ply");
    std::remove("data/config.txt");

    EXPECT_FALSE(fileExists("data/sphere.vdb"));
    EXPECT_FALSE(fileExists("data/sphere.ply"));
    EXPECT_FALSE(fileExists("data/config.txt"));

    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -default keep=1 -sphere r=2 -ls2mesh vdb=0 -write vdb=0 geo=0 data/sphere.vdb data/sphere.ply data/config.txt");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    });

    EXPECT_TRUE(fileExists("data/sphere.vdb"));
    EXPECT_TRUE(fileExists("data/sphere.ply"));
    EXPECT_TRUE(fileExists("data/config.txt"));
}

TEST_F(Test_vdb_tool, ToolConfig)
{
    using namespace openvdb::vdb_tool;

    EXPECT_TRUE(fileExists("data"));
    std::remove("data/sphere.vdb");
    std::remove("data/sphere.ply");
    std::remove("data/config.txt");

    EXPECT_FALSE(fileExists("data/sphere.vdb"));
    EXPECT_FALSE(fileExists("data/sphere.ply"));
    EXPECT_FALSE(fileExists("data/config.txt"));

    // Generate the config file this test exercises. Previously this depended
    // on test ordering with ToolKeep; producing it here keeps the test
    // self-contained and survives --gtest_filter.
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -default keep=1 -sphere r=2 -ls2mesh vdb=0 -write vdb=0 geo=0 data/sphere.vdb data/sphere.ply data/config.txt");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });

    // Remove the data files so we can verify the config alone re-creates them.
    std::remove("data/sphere.vdb");
    std::remove("data/sphere.ply");
    EXPECT_FALSE(fileExists("data/sphere.vdb"));
    EXPECT_FALSE(fileExists("data/sphere.ply"));
    EXPECT_TRUE(fileExists("data/config.txt"));

    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -config data/config.txt");
      Tool vdb_tool(int(args.size()), args.data());
      vdb_tool.run();
    });

    EXPECT_TRUE(fileExists("data/sphere.vdb"));
    EXPECT_TRUE(fileExists("data/sphere.ply"));
    EXPECT_TRUE(fileExists("data/config.txt"));
}

// Tool::Header is a private nested struct, so we exercise it indirectly:
// generate a config file, corrupt its header line, and verify -config rejects it.
TEST_F(Test_vdb_tool, ToolConfigHeader)
{
    using namespace openvdb::vdb_tool;
    EXPECT_TRUE(fileExists("data"));

    const std::string cfg = "data/header_test.txt";
    std::remove(cfg.c_str());

    // Produce a valid config.
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere -write " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    ASSERT_TRUE(fileExists(cfg));

    // The unmodified config must load successfully.
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -config " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    });

    // Helper: replace the first line of the config file with `newHeader`.
    auto rewriteHeader = [&](const std::string &newHeader) {
        std::ifstream in(cfg);
        std::string body((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
        in.close();
        const auto nl = body.find('\n');
        ASSERT_NE(std::string::npos, nl);
        std::ofstream out(cfg, std::ios::trunc);
        out << newHeader << "\n" << body.substr(nl + 1);
    };

    // Incompatible major version (Header parses, isCompatible() returns false).
    rewriteHeader("vdb_tool 999.0.0");
    EXPECT_THROW({
      auto args = getArgs("vdb_tool -quiet -config " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    }, std::invalid_argument);

    // Bad magic (Header constructor throws).
    rewriteHeader("not_vdb_tool 10.8.0");
    EXPECT_THROW({
      auto args = getArgs("vdb_tool -quiet -config " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    }, std::invalid_argument);

    // Malformed header (wrong number of fields).
    rewriteHeader("garbage");
    EXPECT_THROW({
      auto args = getArgs("vdb_tool -quiet -config " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    }, std::invalid_argument);

    std::remove(cfg.c_str());
}

// Runtime action failures are caught centrally by Parser::run() and logged
// as "<action>: skipping due to: <what>" (see Tool's onActionError handler);
// Ordinary failures return false from Tool::run(); control-flow errors and
// errors under -errorOnWarning propagate as exceptions.
static std::string runCapturingClog(const std::string& cmd, bool* success = nullptr)
{
    using namespace openvdb::vdb_tool;
    const auto tmp = tokenize(cmd, " ");
    std::vector<std::unique_ptr<char[]>> owned;
    std::vector<char*> args;
    for (const auto& s : tmp) {
        owned.emplace_back(new char[s.size()+1]);
        std::strcpy(owned.back().get(), s.c_str());
        args.push_back(owned.back().get());
    }
    std::ostringstream oss;
    auto *old = std::clog.rdbuf(oss.rdbuf());
    try {
        Tool tool(int(args.size()), args.data());
        const bool result = tool.run();
        if (success) *success = result;
    } catch (...) {
        std::clog.rdbuf(old);
        throw;
    }
    std::clog.rdbuf(old);
    return oss.str();
}

// Read back just the (single) grid name stored in a .vdb file, without
// loading its tree.
static std::string readGridName(const std::string& path)
{
    openvdb::io::File f(path);
    f.open();
    const std::string name = f.beginName().gridName();
    f.close();
    return name;
}

TEST_F(Test_vdb_tool, ToolConfigLineContinuation)
{
    using namespace openvdb::vdb_tool;

    const std::string cfg = "data/continuation_test.txt";
    const std::string out_vdb = "data/continuation_out.vdb";

    // Reads back the single grid written by a config run and checks that
    // the continuation actually joined the sphere's options: the grid must
    // be named as given on the (continued) name= line, and its world-space
    // active-voxel bbox must reflect the continued radius= line, not a
    // truncated/ignored one. A no-op line-continuation implementation (one
    // that dropped everything after the first backslash) would instead see
    // a bare "sphere" action with default name/radius and fail these checks.
    auto checkSphereOutput = [](const std::string& path, const std::string& expectedName, double expectedRadius) {
        ASSERT_TRUE(openvdb::vdb_tool::fileExists(path));
        openvdb::io::File f(path);
        f.open();
        std::vector<std::string> names;
        for (auto it = f.beginName(); it != f.endName(); ++it) names.push_back(*it);
        f.close();
        ASSERT_EQ(size_t(1), names.size());
        EXPECT_EQ(expectedName, names[0]);

        openvdb::io::File f2(path);
        f2.open();
        auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(f2.readGrid(names[0]));
        f2.close();
        ASSERT_TRUE(grid != nullptr);
        const auto bbox = grid->transform().indexToWorld(grid->evalActiveVoxelBoundingBox());
        const double dx = bbox.max().x() - bbox.min().x();
        // The active bbox spans roughly the diameter (plus narrow-band padding);
        // a generous tolerance still clearly distinguishes this from other radii.
        EXPECT_NEAR(2.0 * expectedRadius, dx, 0.5 * expectedRadius);
    };

    // Write a config that uses backslash line continuation to split a
    // sphere action and its options (including name=) across multiple lines.
    std::remove(cfg.c_str());
    std::remove(out_vdb.c_str());
    {
        std::ofstream out(cfg);
        out << "vdb_tool " << Tool::version() << "\n";
        out << "sphere \\\n";
        out << "  dim=64 \\\n";
        out << "  radius=2.0 \\\n";
        out << "  name=cont_sphere\n";
        out << "write " << out_vdb << "\n";
    }
    ASSERT_TRUE(fileExists(cfg));

    // The config must load and produce a grid named "cont_sphere" with
    // radius=2.0 actually applied.
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -config " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    checkSphereOutput(out_vdb, "cont_sphere", 2.0);
    std::remove(out_vdb.c_str());

    // Verify that comments on a continuation line are stripped before the
    // backslash is checked, so the backslash must precede any comment, and
    // that the resulting sphere still gets its continued options (a
    // different radius than the first case, so the two can't be confused).
    std::remove(cfg.c_str());
    {
        std::ofstream out(cfg);
        out << "vdb_tool " << Tool::version() << "\n";
        out << "sphere \\\n";
        out << "  dim=64 \\\n";
        out << "  radius=1.5 \\ # backslash before comment continues the line\n";
        out << "  name=cont_sphere2\n";
        out << "write " << out_vdb << "\n";
    }
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -config " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    checkSphereOutput(out_vdb, "cont_sphere2", 1.5);

    // A continuation joined without a space before the backslash (e.g.
    // "radius=2.5\") must still get a token separator inserted, so it
    // doesn't concatenate directly onto the next line's first token (which
    // would produce a garbled "radius=2.5name=..." token and a confusing
    // parse error).
    std::remove(cfg.c_str());
    std::remove(out_vdb.c_str());
    {
        std::ofstream out(cfg);
        out << "vdb_tool " << Tool::version() << "\n";
        out << "sphere dim=64 radius=2.5\\\n";
        out << "name=cont_sphere3\n";
        out << "write " << out_vdb << "\n";
    }
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -config " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    checkSphereOutput(out_vdb, "cont_sphere3", 2.5);

    // A trailing "\" on the last line of a config (nothing left to continue
    // onto) must be reported, not silently dropped.
    std::remove(cfg.c_str());
    std::remove(out_vdb.c_str());
    {
        std::ofstream out(cfg);
        out << "vdb_tool " << Tool::version() << "\n";
        out << "sphere dim=64 radius=1.0\\\n";
    }
    EXPECT_THROW({
      auto args = getArgs("vdb_tool -quiet -config " + cfg);
      Tool tool(int(args.size()), args.data());
      tool.run();
    }, std::invalid_argument);

    std::remove(cfg.c_str());
    std::remove(out_vdb.c_str());
}

TEST_F(Test_vdb_tool, ActionCopy)
{
    // -copy: "vdb" and "geo" both default to empty ("omit to skip"), so at
    // least one must be given explicitly; specifying only one must not touch
    // the other stack, even when it is empty.
    using namespace openvdb::vdb_tool;

    // Neither vdb= nor geo= given: the "at least one" guard must fire.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere dim=8 -copy");
      EXPECT_NE(out.find("copy: skipping due to: copy: at least one of"), std::string::npos);
    }

    // geo=0 with no VDB grids on the stack must not touch (or throw over) the
    // empty VDB stack, and must not implicitly copy a grid. Write to a .obj
    // (not .vdb) file so the write actually exercises the Geometry stack.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere -ls2mesh -clear vdb=* geo="
          " -copy geo=0 -write geo=0 keep=true data/test_copy_geo.obj");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }
    ASSERT_TRUE(fileExists("data/test_copy_geo.obj"));
    std::remove("data/test_copy_geo.obj");

    // vdb=0 with a prefix produces a second, independently-named grid; the
    // original grid must be left untouched.
    std::remove("data/test_copy_vdb.vdb");
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere name=orig dim=8"
                          " -copy vdb=0 prefix=copy_"
                          " -write vdb=* keep=true data/test_copy_vdb.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    ASSERT_TRUE(fileExists("data/test_copy_vdb.vdb"));
    {
      openvdb::io::File f("data/test_copy_vdb.vdb");
      f.open();
      std::set<std::string> names;
      for (auto it = f.beginName(); it != f.endName(); ++it) names.insert(*it);
      f.close();
      EXPECT_EQ(size_t(2), names.size());
      EXPECT_TRUE(names.count("orig"));
      EXPECT_TRUE(names.count("copy_orig"));
    }
    std::remove("data/test_copy_vdb.vdb");

    // copy must be an independent deep copy, not an alias: overwriting the
    // copy's background via -forAllValues' explicit "background=" option
    // must leave the original's background untouched.
    std::remove("data/test_copy_indep_copy.vdb");
    std::remove("data/test_copy_indep_orig.vdb");
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere name=orig dim=16"
                          " -copy vdb=0 prefix=copy_"
                          " -forAllValues vdb=0 v background=999.0"
                          " -write vdb=0 keep=true data/test_copy_indep_copy.vdb"
                          " -write vdb=1 data/test_copy_indep_orig.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    {
      openvdb::io::File cf("data/test_copy_indep_copy.vdb");
      cf.open();
      auto copyGrid = openvdb::gridPtrCast<openvdb::FloatGrid>(cf.readGrid(cf.beginName().gridName()));
      cf.close();
      openvdb::io::File of("data/test_copy_indep_orig.vdb");
      of.open();
      auto origGrid = openvdb::gridPtrCast<openvdb::FloatGrid>(of.readGrid(of.beginName().gridName()));
      of.close();
      ASSERT_TRUE(copyGrid != nullptr);
      ASSERT_TRUE(origGrid != nullptr);
      EXPECT_NEAR(999.0f, copyGrid->background(), 1e-4f);
      EXPECT_NE(999.0f, origGrid->background());
    }
    std::remove("data/test_copy_indep_copy.vdb");
    std::remove("data/test_copy_indep_orig.vdb");

    // Indices are validated up front: an out-of-range index in the same
    // vdb= list must abort the whole copy, leaving the stack untouched
    // rather than applying the valid indices and skipping the bad one.
    std::remove("data/test_copy_oob.vdb");
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere name=only dim=8"
          " -copy vdb=0,5"
          " -write vdb=* keep=true data/test_copy_oob.vdb");
      EXPECT_NE(out.find("copy: skipping due to"), std::string::npos);
    }
    ASSERT_TRUE(fileExists("data/test_copy_oob.vdb"));
    {
      openvdb::io::File f("data/test_copy_oob.vdb");
      f.open();
      int count = 0;
      for (auto it = f.beginName(); it != f.endName(); ++it) ++count;
      f.close();
      EXPECT_EQ(1, count);// no copy was made: still just "only" on the stack
    }
    std::remove("data/test_copy_oob.vdb");
}// ActionCopy

TEST_F(Test_vdb_tool, ActionRenameSwap)
{
    using namespace openvdb::vdb_tool;

    std::remove("data/test_rename.vdb");
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere name=a dim=8 -sphere name=b dim=8"
                          " -rename vdb=0 name=renamed"
                          " -write vdb=* keep=true data/test_rename.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    {
      openvdb::io::File f("data/test_rename.vdb");
      f.open();
      std::set<std::string> names;
      for (auto it = f.beginName(); it != f.endName(); ++it) names.insert(*it);
      f.close();
      // grid 0 (the most recently added, "b") was renamed; "a" is untouched.
      EXPECT_TRUE(names.count("a"));
      EXPECT_TRUE(names.count("renamed"));
      EXPECT_FALSE(names.count("b"));
    }
    std::remove("data/test_rename.vdb");

    // rename rejects an empty name and leaves the grid untouched.
    std::remove("data/test_rename_empty.vdb");
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere name=a dim=8 -rename vdb=0 name="
          " -write vdb=0 data/test_rename_empty.vdb");
      EXPECT_NE(out.find("rename: skipping due to"), std::string::npos);
    }
    ASSERT_TRUE(fileExists("data/test_rename_empty.vdb"));
    EXPECT_EQ(std::string("a"), readGridName("data/test_rename_empty.vdb"));
    std::remove("data/test_rename_empty.vdb");

    // swap actually reorders the stack: before the swap, age 0 is "b" (most
    // recently added) and age 1 is "a"; after "-swap vdb=0,1" the names at
    // those two ages must be exchanged.
    std::remove("data/test_swap_0.vdb");
    std::remove("data/test_swap_1.vdb");
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere name=a dim=8 -sphere name=b dim=8"
                          " -swap vdb=0,1"
                          " -write vdb=0 keep=true data/test_swap_0.vdb"
                          " -write vdb=1 data/test_swap_1.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    ASSERT_TRUE(fileExists("data/test_swap_0.vdb"));
    ASSERT_TRUE(fileExists("data/test_swap_1.vdb"));
    EXPECT_EQ(std::string("a"), readGridName("data/test_swap_0.vdb"));
    EXPECT_EQ(std::string("b"), readGridName("data/test_swap_1.vdb"));
    std::remove("data/test_swap_0.vdb");
    std::remove("data/test_swap_1.vdb");

    // swap requires exactly two distinct ages; a single-entry stack must be
    // reported as a (non-fatal, by default) action error, not crash the run.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere name=a dim=8 -swap vdb=0,1");
      EXPECT_NE(out.find("swap: skipping due to"), std::string::npos);
    }

    // Since -difference is not commutative (A-B != B-A), swapping the two
    // inputs beforehand must change the result. Two overlapping, differently
    // sized/offset spheres on a shared transform (same voxel size) so the
    // difference is purely a CSG effect, not a levelSetRebuild side-effect.
    auto activeVoxelsAfterDifference = [](const std::string& cmd, const std::string& path) {
        auto args = getArgs(cmd);
        Tool tool(int(args.size()), args.data());
        tool.run();
        openvdb::io::File f(path);
        f.open();
        auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(f.readGrid(f.beginName().gridName()));
        f.close();
        return grid ? grid->activeVoxelCount() : openvdb::Index64(0);
    };
    const std::string spheres = " -sphere name=a voxel=0.05 radius=1.0 center=(0,0,0)"
                                 " -sphere name=b voxel=0.05 radius=0.6 center=(0.5,0,0)";
    std::remove("data/test_csg_noswap.vdb");
    std::remove("data/test_csg_swap.vdb");
    const auto noSwapCount = activeVoxelsAfterDifference(
        "vdb_tool -quiet" + spheres + " -difference -write vdb=0 data/test_csg_noswap.vdb",
        "data/test_csg_noswap.vdb");
    const auto swapCount = activeVoxelsAfterDifference(
        "vdb_tool -quiet" + spheres + " -swap vdb=0,1 -difference -write vdb=0 data/test_csg_swap.vdb",
        "data/test_csg_swap.vdb");
    EXPECT_NE(noSwapCount, swapCount);
    std::remove("data/test_csg_noswap.vdb");
    std::remove("data/test_csg_swap.vdb");
}// ActionRenameSwap

TEST_F(Test_vdb_tool, ActionDiagnose)
{
    // -diagnose runs OpenVDB's built-in level-set/fog-volume checks. Build a
    // level set with an invalid (non-positive) background directly, since
    // that violates the level-set invariant checkLevelSet() looks for.
    using namespace openvdb::vdb_tool;
    using GridT = openvdb::FloatGrid;

    {
      GridT::Ptr bad = GridT::create(/*background=*/0.0f);
      bad->setGridClass(openvdb::GRID_LEVEL_SET);
      bad->setName("bad_ls");
      openvdb::io::File("data/test_diagnose_bad.vdb").write({bad});
    }

    // Default (fatal=false): a failing grid is reported as FAILED, and the
    // action does not escalate to an error.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -read data/test_diagnose_bad.vdb -diagnose");
      EXPECT_NE(out.find("bad_ls] FAILED"), std::string::npos);
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }

    // fatal=true: a failing grid raises internally, which Tool::run() (via
    // the default non-fatal onActionError policy) reports as a skipped action.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -read data/test_diagnose_bad.vdb -diagnose fatal=true");
      EXPECT_NE(out.find("diagnose: skipping due to: diagnose: one or more grids failed validation"), std::string::npos);
    }

    // A valid level set must pass, even with fatal=true.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere dim=32 -diagnose fatal=true");
      EXPECT_NE(out.find("] OK"), std::string::npos);
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }

    std::remove("data/test_diagnose_bad.vdb");
}// ActionDiagnose

TEST_F(Test_vdb_tool, ActionStats)
{
    // -stats must not silently skip non-FloatGrid value types: background is
    // reported for any numeric grid type, not just FloatGrid.
    using namespace openvdb::vdb_tool;

    {
      openvdb::Int32Grid::Ptr grid = openvdb::Int32Grid::create(/*background=*/7);
      grid->setName("int_grid");
      auto acc = grid->getAccessor();
      acc.setValue(openvdb::Coord(0, 0, 0), 3);
      acc.setValue(openvdb::Coord(1, 0, 0), 9);
      openvdb::io::File("data/test_stats_int.vdb").write({grid});
    }

    std::ostringstream oss;
    auto *old = std::clog.rdbuf(oss.rdbuf());
    try {
      auto args = getArgs("vdb_tool -quiet -read data/test_stats_int.vdb -stats");
      Tool tool(int(args.size()), args.data());
      tool.run();
      std::clog.rdbuf(old);
    } catch (...) {
      std::clog.rdbuf(old);
      throw;
    }
    const std::string out = oss.str();
    // Background (7) must be printed; the old "(not a FloatGrid, skipped)"
    // fallback must be gone.
    EXPECT_NE(out.find("int_grid"), std::string::npos);
    EXPECT_NE(out.find("7"), std::string::npos);
    EXPECT_EQ(out.find("skipped"), std::string::npos);

    std::remove("data/test_stats_int.vdb");

    // A grid with no active voxels has no min/max/mean/stddev; -stats must
    // print "(empty)" rather than the +-inf/NaN sentinels math::Stats
    // initializes to when nothing was ever added to it.
    {
      openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(0.0f);
      grid->setName("empty_grid");
      openvdb::io::File("data/test_stats_empty.vdb").write({grid});
    }

    std::ostringstream oss2;
    auto *old2 = std::clog.rdbuf(oss2.rdbuf());
    try {
      auto args = getArgs("vdb_tool -quiet -read data/test_stats_empty.vdb -stats");
      Tool tool(int(args.size()), args.data());
      tool.run();
      std::clog.rdbuf(old2);
    } catch (...) {
      std::clog.rdbuf(old2);
      throw;
    }
    const std::string out2 = oss2.str();
    EXPECT_NE(out2.find("empty_grid"), std::string::npos);
    EXPECT_NE(out2.find("(empty)"), std::string::npos);
    EXPECT_EQ(out2.find("inf"), std::string::npos);
    EXPECT_EQ(out2.find("nan"), std::string::npos);

    std::remove("data/test_stats_empty.vdb");

    // Vector grids report statistics of the vector MAGNITUDE (tools::statistics
    // reduces a vector value to val.length()), rather than being skipped. The
    // background column still shows the vector itself, so a legend explains the
    // mixed interpretation.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=32 -grad -stats vdb=0");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      EXPECT_NE(out.find("grad_sphere"), std::string::npos);
      EXPECT_NE(out.find("[0, 0, 0]"), std::string::npos);// background, as a vector
      EXPECT_NE(out.find("vector magnitude |v|"), std::string::npos);// legend
      // The magnitude columns must hold real numbers, not the old "(n/a)" filler.
      EXPECT_EQ(out.find("(n/a)      (n/a)"), std::string::npos);
    }

    // ...and the legend must NOT appear when only scalar grids were reported.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere r=1 dim=16 -stats vdb=0");
      EXPECT_EQ(out.find("vector magnitude |v|"), std::string::npos);
    }
}// ActionStats

TEST_F(Test_vdb_tool, ActionCompositeDivide)
{
    // -divide computes A/B in place via tools::compDiv, which is plain
    // floating-point division: division by zero yields +/-inf rather than
    // throwing. Exercise both the ordinary and the zero-divisor case.
    using namespace openvdb::vdb_tool;
    using GridT = openvdb::FloatGrid;

    auto readResult = [](const std::string& path) {
        openvdb::io::File f(path);
        f.open();
        return openvdb::gridPtrCast<GridT>(f.readGrid(f.beginName().gridName()));
    };

    // (0,0,0): ordinary division. (1,0,0): active-zero divisor. (2,0,0): A is
    // active but B is left untouched (inactive, so B contributes its 0.0f
    // background) -- the "inactive-B-voxel" case called out in review.
    {
      GridT::Ptr a = GridT::create(0.0f);
      a->setName("A");
      auto aAcc = a->getAccessor();
      aAcc.setValue(openvdb::Coord(0, 0, 0), 10.0f);
      aAcc.setValue(openvdb::Coord(1, 0, 0), 4.0f);
      aAcc.setValue(openvdb::Coord(2, 0, 0), 6.0f);
      openvdb::io::File("data/test_div_a.vdb").write({a});

      GridT::Ptr b = GridT::create(0.0f);
      b->setName("B");
      auto bAcc = b->getAccessor();
      bAcc.setValue(openvdb::Coord(0, 0, 0), 2.0f);
      bAcc.setValue(openvdb::Coord(1, 0, 0), 0.0f);
      // (2,0,0) intentionally left inactive in B.
      openvdb::io::File("data/test_div_b.vdb").write({b});
    }

    EXPECT_NO_THROW({
      // Stack after both reads (top=most recent): [A, B] => age 0 = B, age 1 = A.
      auto args = getArgs("vdb_tool -quiet -read data/test_div_a.vdb -read data/test_div_b.vdb"
                          " -divide vdb=1,0"
                          " -write vdb=0 data/test_div_out.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });

    auto result = readResult("data/test_div_out.vdb");
    ASSERT_TRUE(result != nullptr);
    auto acc = result->getConstAccessor();
    EXPECT_NEAR(5.0f, acc.getValue(openvdb::Coord(0, 0, 0)), 1e-5f);// 10/2
    EXPECT_TRUE(std::isinf(acc.getValue(openvdb::Coord(1, 0, 0))));// 4/0 (active zero)
    EXPECT_TRUE(std::isinf(acc.getValue(openvdb::Coord(2, 0, 0))));// 6/0 (inactive-B background)

    std::remove("data/test_div_a.vdb");
    std::remove("data/test_div_b.vdb");
    std::remove("data/test_div_out.vdb");
}// ActionCompositeDivide

TEST_F(Test_vdb_tool, ActionMultiply)
{
    // -multiply computes A*B per voxel in place via tools::compMul.
    using namespace openvdb::vdb_tool;
    using GridT = openvdb::FloatGrid;

    GridT::Ptr a = GridT::create(0.0f);
    a->setName("A");
    a->getAccessor().setValue(openvdb::Coord(0, 0, 0), 3.0f);
    openvdb::io::File("data/test_mul_a.vdb").write({a});

    GridT::Ptr b = GridT::create(0.0f);
    b->setName("B");
    b->getAccessor().setValue(openvdb::Coord(0, 0, 0), 7.0f);
    openvdb::io::File("data/test_mul_b.vdb").write({b});

    EXPECT_NO_THROW({
      // Stack after both reads (top=most recent): [A, B] => age 0 = B, age 1 = A.
      auto args = getArgs("vdb_tool -quiet -read data/test_mul_a.vdb -read data/test_mul_b.vdb"
                          " -multiply vdb=1,0"
                          " -write vdb=0 data/test_mul_out.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });

    openvdb::io::File f("data/test_mul_out.vdb");
    f.open();
    auto result = openvdb::gridPtrCast<GridT>(f.readGrid(f.beginName().gridName()));
    f.close();
    ASSERT_TRUE(result != nullptr);
    EXPECT_NEAR(21.0f, result->getConstAccessor().getValue(openvdb::Coord(0, 0, 0)), 1e-5f);// 3*7

    std::remove("data/test_mul_a.vdb");
    std::remove("data/test_mul_b.vdb");
    std::remove("data/test_mul_out.vdb");
}// ActionMultiply

TEST_F(Test_vdb_tool, StackOptionNameResolution)
{
    // "vdb"/"geo" options accept a grid/geometry name wherever a stack age is
    // accepted: Tool::resolveStackOption() (installed as Parser::onGetOption)
    // translates each non-numeric token into the stack age of the entry with that
    // exact name, on every read of the option.
    using namespace openvdb::vdb_tool;

    // A plain name resolves to its (single) age, same as the equivalent index.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere name=a dim=8 -sphere name=b dim=8 -stats vdb=b");
      EXPECT_NE(out.find("age"), std::string::npos);
      // age 0 is "b" (most recently added); the name lookup must resolve to it,
      // not to age 1 ("a").
      EXPECT_NE(out.find("0  b"), std::string::npos);
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }

    // A name matching MORE than one entry is rejected rather than expanded to a
    // list of ages. Expansion would be unsafe: most actions read "vdb"/"geo" as a
    // single age via get<int>() and cannot parse a list, and list consumers such as
    // -clear erase by index while iterating, so a multi-age value can delete the
    // wrong grid. The error names the ambiguous ages so the user can pick one.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere name=a dim=8 -sphere name=other dim=8 -sphere name=a dim=8"
          " -stats vdb=1,a");
      EXPECT_NE(out.find("the name \"a\" is ambiguous"), std::string::npos);
      EXPECT_NE(out.find("ages 0,2"), std::string::npos);
    }

    // ...and an ambiguous name must abort the action BEFORE it mutates the stack,
    // so -clear leaves every grid in place rather than partially deleting.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -sphere name=x dim=8 -sphere name=mid dim=8 -sphere name=x dim=8"
          " -clear vdb=x -print");
      EXPECT_NE(out.find("is ambiguous"), std::string::npos);
      // All three grids survive: two named "x" (ages 0 and 2) plus "mid".
      EXPECT_NE(out.find("0  x"), std::string::npos);
      EXPECT_NE(out.find("1  mid"), std::string::npos);
      EXPECT_NE(out.find("2  x"), std::string::npos);
    }

    // A singleton consumer (rename reads get<int>("vdb")) rejects an ambiguous
    // name with the same clear message rather than a raw "invalid int" parse error.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere name=x dim=8 -sphere name=mid dim=8 -sphere name=x dim=8"
          " -rename vdb=x name=r");
      EXPECT_NE(out.find("is ambiguous"), std::string::npos);
      EXPECT_EQ(out.find("invalid int"), std::string::npos);
    }

    // A name that matches nothing on the stack is reported exactly like an
    // out-of-range numeric index: a non-fatal, logged "skipping due to" error
    // naming the culprit, not a silent no-op.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere name=a dim=8 -stats vdb=nope");
      EXPECT_NE(out.find("stats: skipping due to: stats: no VDB grid named \"nope\" on the stack"),
                std::string::npos);
    }

    // "*" and "" (omitted) must still pass through untouched.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere name=a dim=8 -stats vdb=*");
      EXPECT_NE(out.find("0  a"), std::string::npos);
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }

    // "geo" resolves names against the Geometry stack independently of "vdb".
    {
      std::remove("data/test_geo_name.obj");
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere dim=8 -ls2mesh name=mesh_a"
          " -rename geo=mesh_a name=renamed"
          " -write geo=0 data/test_geo_name.obj");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      EXPECT_TRUE(fileExists("data/test_geo_name.obj"));
      std::remove("data/test_geo_name.obj");
    }

    // REGRESSION: resolution must NOT be written back into the option. A loop body
    // revisits the same Action every iteration, so the stored value has to remain the
    // source expression "{$v}" and be re-expanded (and re-resolved) each time. Writing
    // the first iteration's resolved age back into the option would pin every later
    // iteration to that same grid.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere name=a dim=8 -sphere name=b dim=8"
          " -for v=0,2 -stats vdb={$v} -end");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      // Iteration v=0 reports age 0 ("b"), iteration v=1 reports age 1 ("a").
      EXPECT_NE(out.find("0  b"), std::string::npos);
      EXPECT_NE(out.find("1  a"), std::string::npos);
    }

    // Same guarantee for a NAME inside a loop body: it must be re-resolved against
    // the current stack on every iteration, not frozen after the first.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere name=a dim=8 -for v=0,2 -sphere name=b dim=8"
          " -stats vdb=a -clear vdb=0 -end");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      // "a" sits at age 1 while the loop-created "b" is on top, both iterations.
      EXPECT_NE(out.find("1  a"), std::string::npos);
      EXPECT_EQ(out.find("0  a"), std::string::npos);
    }
}// StackOptionNameResolution

TEST_F(Test_vdb_tool, ActionClearMultipleAges)
{
    // -clear resolves every requested age to a list iterator before erasing any of
    // them. Erasing inside the loop shifted the remaining entries (an age is a
    // distance from the back of the stack) and left earlier deletions in place when
    // a later age turned out to be invalid.
    using namespace openvdb::vdb_tool;

    // Stack [a,b,c] => age 0=c, 1=b, 2=a. Clearing 0 and 2 must remove c and a and
    // leave exactly b. Previously age 0 was erased, the stack shrank to 2, and the
    // action then failed on age 2 having already destroyed a grid.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -sphere name=a dim=8 -sphere name=b dim=8 -sphere name=c dim=8"
          " -clear vdb=0,2 -print");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      EXPECT_NE(out.find("0  b"), std::string::npos);
      EXPECT_EQ(out.find("  a "), std::string::npos);
      EXPECT_EQ(out.find("  c "), std::string::npos);
    }

    // An out-of-range age anywhere in the list must abort with NOTHING deleted,
    // matching how -copy validates every index before making any copies.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -sphere name=a dim=8 -sphere name=b dim=8 -clear vdb=1,99 -print");
      EXPECT_NE(out.find("skipping due to"), std::string::npos);
      EXPECT_NE(out.find("0  b"), std::string::npos);
      EXPECT_NE(out.find("1  a"), std::string::npos);
    }

    // A repeated age refers to one entry, so it must delete one grid -- and must not
    // erase the same list iterator twice, which is undefined behaviour.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -sphere name=a dim=8 -sphere name=b dim=8 -sphere name=c dim=8"
          " -clear vdb=0,0 -print");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      EXPECT_NE(out.find("0  b"), std::string::npos);
      EXPECT_NE(out.find("1  a"), std::string::npos);
      EXPECT_EQ(out.find("  c "), std::string::npos);
    }

    // The Geometry stack takes the identical path.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -sphere dim=8 -ls2mesh name=m1 -sphere dim=8 -ls2mesh name=m2"
          " -sphere dim=8 -ls2mesh name=m3 -clear vdb=* geo=0,2 -print");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      EXPECT_NE(out.find("0  m2"), std::string::npos);
      EXPECT_EQ(out.find("m1"), std::string::npos);
      EXPECT_EQ(out.find("m3"), std::string::npos);
    }
}// ActionClearMultipleAges
TEST_F(Test_vdb_tool, ActionHistogram)
{
    // -histogram bins the active values of a grid and renders an ASCII bar chart.
    using namespace openvdb::vdb_tool;

    // A fog volume is the important case: its interior is exactly its maximum
    // value, and every one of those voxels lands on the histogram's upper bound.
    // (That used to overflow math::Histogram's bin array -- see TestStats.cc.)
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=32 -ls2fog -histogram bins=4");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      EXPECT_NE(out.find("4 bins over"), std::string::npos);
      EXPECT_NE(out.find("#"), std::string::npos);// at least one bar was drawn
      // The last bin is inclusive ("]"), every other bin half-open (")").
      EXPECT_NE(out.find("]"), std::string::npos);
    }

    // Bin counts must sum to the reported sample total.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=32 -histogram bins=5");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      EXPECT_NE(out.find("5 bins over"), std::string::npos);
    }

    // A constant-valued grid has no range to bin, and must say so rather than
    // throwing out of math::Histogram (which requires min < max).
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=16 -forOnValues v=1 -histogram");
      EXPECT_NE(out.find("constant value"), std::string::npos);
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }

    // Vector grids are binned by magnitude (tools::histogram reduces a vector to
    // val.length()), NOT skipped. The gradient of a level set is the useful case:
    // |grad(phi)| should be ~1 for a true signed distance field, so the histogram
    // doubles as an Eikonal-condition check.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=32 -grad -histogram vdb=0 bins=4");
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
      EXPECT_NE(out.find("(vec3s)"), std::string::npos);
      // The summary must flag that the bins are magnitudes, not raw values.
      EXPECT_NE(out.find("(by vector magnitude)"), std::string::npos);
      EXPECT_NE(out.find("4 bins over"), std::string::npos);
      EXPECT_EQ(out.find("unsupported value type"), std::string::npos);
    }

    // A genuinely unsupported value type (e.g. a point grid) is still skipped
    // with a note rather than raising.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=16 -scatter count=64 -points2vdb -histogram vdb=0");
      EXPECT_NE(out.find("unsupported value type"), std::string::npos);
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }

    // An explicit range clips the data, and the summary reports how many of the
    // active voxels actually fell inside it.
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=32 -ls2fog -histogram bins=2 min=0.9 max=1.0");
      EXPECT_NE(out.find("2 bins over [0.9, 1]"), std::string::npos);
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }
    {// a range that excludes everything is reported, not silently empty
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=16 -ls2fog -histogram min=5 max=6");
      EXPECT_NE(out.find("none of the"), std::string::npos);
    }

    // Degenerate bins/cols and an inverted range are rejected with clear errors.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere dim=16 -histogram bins=0");
      EXPECT_NE(out.find("\"bins\" must be at least 1"), std::string::npos);
    }
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere dim=16 -histogram cols=0");
      EXPECT_NE(out.find("\"cols\" must be at least 1"), std::string::npos);
    }
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere dim=16 -histogram min=1 max=0");
      EXPECT_NE(out.find("\"min\" must be less than \"max\""), std::string::npos);
    }

    // An out-of-range age is reported like every other action's vdb= handling.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -sphere dim=16 -histogram vdb=7");
      EXPECT_NE(out.find("is out of range"), std::string::npos);
    }

    // With no grids on the stack the action is a no-op, not an error.
    {
      const std::string out = runCapturingClog("vdb_tool -quiet -histogram");
      EXPECT_NE(out.find("no grids on stack"), std::string::npos);
      EXPECT_EQ(out.find("skipping due to"), std::string::npos);
    }

    // Per-bin rows switch std::clog to fixed/low precision; that must not leak
    // into the next grid's summary line (whose range must match its own bin edges).
    {
      const std::string out = runCapturingClog(
          "vdb_tool -quiet -sphere r=1 dim=32 name=a -sphere r=2 dim=32 name=b"
          " -histogram vdb=* bins=2");
      EXPECT_NE(out.find("\"a\""), std::string::npos);
      EXPECT_NE(out.find("\"b\""), std::string::npos);
      // Six significant digits in both summaries, i.e. not truncated to "[-0.2, 0.2]".
      EXPECT_NE(out.find("over [-0.230769,"), std::string::npos);
      EXPECT_NE(out.find("over [-0.461538,"), std::string::npos);
    }
}// ActionHistogram

// Exercises the ShrinkWrap.h API directly (PolySoup, the ShrinkWrap<GridType>
// class and the shrinkWrap() free-function overloads),
// independent of the vdb_tool command-line action.
TEST_F(Test_vdb_tool, ShrinkWrapClassAPI)
{
    using namespace openvdb::vdb_tool;
    using GridT = openvdb::FloatGrid;

    // A simple watertight quad-cube, large enough that a halfWidth=3 narrow
    // band fits comfortably inside its bounding box at the tested resolutions.
    auto makeCubeSoup = []() {
        PolySoup poly;
        poly.vtx = {
            openvdb::Vec3s(0, 0, 0), openvdb::Vec3s(2, 0, 0), openvdb::Vec3s(2, 2, 0), openvdb::Vec3s(0, 2, 0),
            openvdb::Vec3s(0, 0, 2), openvdb::Vec3s(2, 0, 2), openvdb::Vec3s(2, 2, 2), openvdb::Vec3s(0, 2, 2)};
        poly.quad = {
            openvdb::Vec4I(0, 1, 2, 3), openvdb::Vec4I(4, 5, 6, 7), openvdb::Vec4I(0, 1, 5, 4),
            openvdb::Vec4I(1, 2, 6, 5), openvdb::Vec4I(2, 3, 7, 6), openvdb::Vec4I(3, 0, 4, 7)};
        return poly;
    };

    // ShrinkWrap<GridT>::getBBox()
    {
        const PolySoup poly = makeCubeSoup();
        const auto bbox = ShrinkWrap<GridT>::getBBox(poly.vtx);
        EXPECT_TRUE(bbox.isSorted());
        EXPECT_EQ(bbox.min(), openvdb::Vec3f(0, 0, 0));
        EXPECT_EQ(bbox.max(), openvdb::Vec3f(2, 2, 2));
    }

    // Exercise bounding-box reduction across multiple TBB ranges and empty input.
    {
        std::vector<openvdb::Vec3s> points;
        openvdb::math::BBox<openvdb::Vec3s> expected;
        for (int i = 0; i < 8193; ++i) {
            points.emplace_back(float(i), float(i % 137) - 68.0f, -float(i));
            expected.expand(points.back());
        }
        for (int repeat = 0; repeat < 4; ++repeat) {
            EXPECT_EQ(ShrinkWrap<GridT>::getBBox(points), expected);
        }
        EXPECT_FALSE(ShrinkWrap<GridT>::getBBox({}));
    }

    // Reusing an instance must produce the same hierarchy as a fresh instance,
    // including switching between the seeded and iterative overloads.
    {
        // The coarsest voxel size that still yields multi-level hierarchies keeps this fast.
        constexpr float dx = 0.25f;
        ShrinkWrap<GridT> reused(makeCubeSoup(), dx);
        for (bool conservative : {false, true}) {
            for (int mode : {1, 0, 2, 1, 2, 0}) {
                SCOPED_TRACE(::testing::Message() << "mode=" << mode
                             << ", conservative=" << conservative);
                auto process = [mode, conservative](ShrinkWrap<GridT>& sw) {
                    if (mode == 0) sw.process(0.0f, conservative);
                    else if (mode == 1) sw.process(1.5f, conservative);
                    else sw.process(0.0f, 2, conservative);
                };
                ShrinkWrap<GridT> fresh(makeCubeSoup(), dx);
                process(fresh);
                process(reused);
                ASSERT_EQ(reused.gridCount(), fresh.gridCount());
                for (size_t level = 0; level < fresh.gridCount(); ++level) {
                    const auto actual = reused.grid(int(level));
                    const auto expected = fresh.grid(int(level));
                    EXPECT_EQ(actual->transform(), expected->transform());
                    EXPECT_EQ(actual->activeVoxelCount(), expected->activeVoxelCount());
                    EXPECT_DOUBLE_EQ(maxFieldResidual(*actual, *expected), 0.0);
                }
            }
        }

        // Both validation errors and failures after offset generation preserve
        // the last successful hierarchy, with no partially rebuilt output.
        const auto previous = reused.grids();
        EXPECT_THROW(reused.process(-1.0f), openvdb::ValueError);
        EXPECT_THROW(reused.process(0.0f, 0), openvdb::ValueError);
        EXPECT_TRUE(reused.grids() == previous);
        auto failDuringRefinement = [](const std::string& message) {
            if (message.find("Shrink wrap iteration=") == 0) {
                throw std::runtime_error("test progress callback failure");
            }
        };
        EXPECT_THROW(reused.process(1.5f, false, &failDuringRefinement), std::runtime_error);
        EXPECT_TRUE(reused.grids() == previous);
        EXPECT_THROW(reused.process(0.0f, 2, false, &failDuringRefinement), std::runtime_error);
        EXPECT_TRUE(reused.grids() == previous);
        reused.process();
        ShrinkWrap<GridT> fresh(makeCubeSoup(), dx);
        fresh.process();
        EXPECT_DOUBLE_EQ(maxFieldResidual(*reused.grid(), *fresh.grid()), 0.0);
    }

    // The free functions reject invalid parameters before taking ownership of the input.
    {
        auto expectRejected = [&](float threshold, int erode, bool thresholdSeed,
                                  float voxelSize = 0.25f, float halfWidth = 3.0f) {
            SCOPED_TRACE(::testing::Message() << "threshold=" << threshold << ", erode="
                         << erode << ", thresholdSeed=" << thresholdSeed << ", voxelSize="
                         << voxelSize << ", halfWidth=" << halfWidth);
            PolySoup poly = makeCubeSoup();
            EXPECT_THROW(shrinkWrap<GridT>(std::move(poly), voxelSize, threshold, erode,
                                           false, thresholdSeed, halfWidth), openvdb::ValueError);
            EXPECT_EQ(poly.vtx.size(), size_t(8));
            EXPECT_EQ(poly.quad.size(), size_t(6));
            PolySoup soup = makeCubeSoup();
            EXPECT_THROW(shrinkWrap<GridT>(soup.vtx, soup.tri, soup.quad, soup.bbox, voxelSize,
                                           threshold, erode, false, thresholdSeed, halfWidth),
                         openvdb::ValueError);
            EXPECT_EQ(soup.vtx.size(), size_t(8));
            EXPECT_EQ(soup.quad.size(), size_t(6));
        };
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (bool thresholdSeed : {false, true}) {
            expectRejected(-1.0f, 2, thresholdSeed);
            expectRejected(nan, 2, thresholdSeed);
            for (float invalid : {-0.25f, 0.0f, nan}) {
                expectRejected(0.0f, 2, thresholdSeed, /*voxelSize=*/invalid);
                expectRejected(0.0f, 2, thresholdSeed, 0.25f, /*halfWidth=*/invalid);
            }
        }
        expectRejected(0.0f, 0, false);

        // The constructor also validates before taking ownership.
        PolySoup poly = makeCubeSoup();
        EXPECT_THROW(ShrinkWrap<GridT>(std::move(poly), -0.25f), openvdb::ValueError);
        EXPECT_THROW(ShrinkWrap<GridT>(std::move(poly), 0.25f, 0.0f), openvdb::ValueError);
        EXPECT_EQ(poly.vtx.size(), size_t(8));
        EXPECT_EQ(poly.quad.size(), size_t(6));
    }

    // Constructor + process() + LOD accessors (grid/grids/gridCount/mesh).
    {
        ShrinkWrap<GridT> sw(makeCubeSoup(), /*minVoxelSize*/0.125f);
        EXPECT_GT(sw.minVoxelSize(), 0.0f);
        EXPECT_GT(sw.maxVoxelSize(), sw.minVoxelSize());
        EXPECT_FLOAT_EQ(sw.halfWidth(), 3.0f);

        Spinner spin;
        sw.process(/*closingThreshold*/0.0f, /*maxErodeIterations*/8,
                   /*useConservativeOffset*/false, &spin);

        ASSERT_GT(sw.gridCount(), size_t(0));
        ASSERT_TRUE(sw.grid(0) != nullptr);
        EXPECT_GT(sw.grid(0)->activeVoxelCount(), openvdb::Index64(0));
        EXPECT_EQ(sw.grids().size(), sw.gridCount());

        const PolySoup &meshed = sw.mesh(0, /*adaptivity*/0.0f);
        EXPECT_GT(meshed.vtx.size(), size_t(0));
    }

    // Enclosing offsets with and without the conservative barrier.
    for (bool useConservativeOffset : {false, true}) {
        ShrinkWrap<GridT> sw(makeCubeSoup(), /*minVoxelSize*/0.25f);
        auto grid = sw.offset(sw.minVoxelSize(), useConservativeOffset);
        ASSERT_TRUE(grid != nullptr);
        EXPECT_GT(grid->activeVoxelCount(), openvdb::Index64(0));
    }

    // offset() rejects invalid spacing.
    {
        ShrinkWrap<GridT> sw(makeCubeSoup(), 0.25f);
        EXPECT_THROW(sw.offset(0.0f), openvdb::ValueError);
    }

    // Constructor validation.
    EXPECT_THROW((ShrinkWrap<GridT>(makeCubeSoup(), 0.25f, /*width*/0.0f)), openvdb::ValueError);
    EXPECT_THROW((ShrinkWrap<GridT>(PolySoup(), 0.25f)), openvdb::ValueError);// no geometry

    // Processing parameters are validated before any offsets are generated.
    for (float threshold : {-1.0f, std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()}) {
        ShrinkWrap<GridT> sw(makeCubeSoup(), 0.25f);
        EXPECT_THROW(sw.process(threshold, 128), openvdb::ValueError);
        EXPECT_THROW(sw.process(threshold), openvdb::ValueError);
        EXPECT_EQ(sw.gridCount(), size_t(0));
    }
    for (int maxErodeIterations : {0, -1}) {
        ShrinkWrap<GridT> sw(makeCubeSoup(), 0.25f);
        EXPECT_THROW(sw.process(0.0f, maxErodeIterations), openvdb::ValueError);
        EXPECT_EQ(sw.gridCount(), size_t(0));
    }

    // Check single-offset results from both processing methods, including
    // spacing above maxVoxelSize().
    for (float dx : {0.75f, 1.25f}) {
        for (bool useConservativeOffset : {false, true}) {
            ShrinkWrap<GridT> sw(makeCubeSoup(), dx);
            const auto offset = sw.offset(dx, useConservativeOffset);
            ASSERT_FALSE(offset->empty());

            sw.process(0.0f, 128, useConservativeOffset);
            ASSERT_EQ(sw.gridCount(), size_t(1));
            EXPECT_DOUBLE_EQ(sw.grid()->voxelSize()[0], double(dx));
            EXPECT_DOUBLE_EQ(maxFieldResidual(*offset, *sw.grid()), 0.0);

            ShrinkWrap<GridT> seeded(makeCubeSoup(), dx);
            seeded.process(0.0f, useConservativeOffset);
            ASSERT_EQ(seeded.gridCount(), size_t(1));
            EXPECT_DOUBLE_EQ(seeded.grid()->voxelSize()[0], double(dx));
            EXPECT_DOUBLE_EQ(maxFieldResidual(*offset, *seeded.grid()), 0.0);
        }
    }

    // Default processing uses threshold seeding and returns the finest offset.
    {
        ShrinkWrap<GridT> sw(makeCubeSoup(), 0.25f);
        const auto offset = sw.offset(0.25f);
        sw.process();
        ASSERT_EQ(sw.gridCount(), size_t(1));
        EXPECT_DOUBLE_EQ(maxFieldResidual(*offset, *sw.grid()), 0.0);
    }

    // Non-floating-point grid types are rejected at runtime by the class
    // (the free-standing shrinkWrap() functions instead reject them at
    // compile time via static_assert, so they're not exercised here).
    EXPECT_THROW((ShrinkWrap<openvdb::Int32Grid>(makeCubeSoup(), 0.25f)), openvdb::TypeError);

    // Free function shrinkWrap(): single-grid convenience overload.
    {
        auto grid = shrinkWrap<GridT>(makeCubeSoup(), 0.125f, 0.0f, 8, false, false, 3.0f);
        ASSERT_TRUE(grid != nullptr);
        EXPECT_EQ(grid->getGridClass(), openvdb::GRID_LEVEL_SET);
        EXPECT_GT(grid->activeVoxelCount(), openvdb::Index64(0));
    }

    // Free function shrinkWrap(): vector overload with default settings.
    {
        PolySoup poly = makeCubeSoup();
        std::vector<openvdb::Vec3I> tri;// cube is quad-only
        auto grids = shrinkWrap<GridT>(poly.vtx, tri, poly.quad, poly.bbox, 0.125f);
        EXPECT_GT(grids.size(), size_t(0));
        for (const auto &g : grids) EXPECT_GT(g->activeVoxelCount(), openvdb::Index64(0));
    }

    // The threshold and conservative offset scale determine the iteration limits.
    // With a budget of two, convergence cannot stop either iteration early.
    for (float closingThreshold : {0.0f, 1.0f}) {
        for (bool useConservativeOffset : {false, true}) {
            PolySoup poly = makeCubeSoup();
            int iterations = 0;
            auto progress = [&iterations](const std::string &message) {
                if (message.find("Shrink wrap iteration=") == 0) ++iterations;
            };
            auto grids = shrinkWrap<GridT>(poly.vtx, poly.tri, poly.quad, poly.bbox,
                0.25f, closingThreshold, 2, useConservativeOffset, false, 3.0f, &progress);
            ASSERT_EQ(grids.size(), size_t(2));
            EXPECT_DOUBLE_EQ(grids.front()->voxelSize()[0], 0.25);
            EXPECT_DOUBLE_EQ(grids.back()->voxelSize()[0], 0.5);
            // At threshold 1, only the non-conservative finest offset gets one step.
            EXPECT_EQ(iterations, closingThreshold == 1.0f && !useConservativeOffset ? 3 : 4);
        }
    }

    // Direct threshold arguments select the same seed as the free-function API.
    for (bool useConservativeOffset : {false, true}) {
        ShrinkWrap<GridT> seeded(makeCubeSoup(), 0.25f);
        if (useConservativeOffset) seeded.process(1.5f, true);
        else seeded.process(1.5f);
        ASSERT_EQ(seeded.gridCount(), size_t(useConservativeOffset ? 1 : 2));
        EXPECT_DOUBLE_EQ(seeded.grid()->voxelSize()[0], 0.25);

        const auto grid = shrinkWrap<GridT>(makeCubeSoup(), 0.25f,
            1.5f, 128, useConservativeOffset, true);
        EXPECT_DOUBLE_EQ(maxFieldResidual(*seeded.grid(), *grid), 0.0);
    }
}// ShrinkWrapClassAPI

// Enclosed geometry must not leave active distance samples deep inside the offset.
TEST_F(Test_vdb_tool, ShrinkWrapNestedShellInterior)
{
    using namespace openvdb;
    using namespace openvdb::vdb_tool;
    auto addCube = [](PolySoup& poly, float radius) {
        const int first = static_cast<int>(poly.vtx.size());
        for (const Vec3s& p : {Vec3s(-1, -1, -1), Vec3s(1, -1, -1),
                              Vec3s(1, 1, -1), Vec3s(-1, 1, -1),
                              Vec3s(-1, -1, 1), Vec3s(1, -1, 1),
                              Vec3s(1, 1, 1), Vec3s(-1, 1, 1)}) {
            poly.vtx.push_back(radius * p);
        }
        for (const Vec4I& q : {Vec4I(0, 3, 2, 1), Vec4I(4, 5, 6, 7),
                              Vec4I(0, 1, 5, 4), Vec4I(1, 2, 6, 5),
                              Vec4I(2, 3, 7, 6), Vec4I(3, 0, 4, 7)}) {
            poly.quad.push_back(q + Vec4I(first));
        }
    };

    for (float halfWidth : {3.0f, 3.5f}) {
        for (bool conservative : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "halfWidth=" << halfWidth
                         << ", conservative=" << conservative);
            PolySoup outer;
            addCube(outer, 10.0f);
            ShrinkWrap<FloatGrid> reference(std::move(outer), 1.0f, halfWidth);
            const auto expected = reference.offset(1.0f, conservative);
            ASSERT_FALSE(expected->empty());
            const auto surface = tools::extractIsosurfaceMask(expected->tree(), 0.0f);

            // The radius-four inner shell shares a UDF component with the outer
            // shell. The smaller shell also exercises separate UDF components
            // at halfWidth=3 without the conservative offset. Both must be
            // filled by the enclosing outer shell.
            for (float innerRadius : {0.5f, 4.0f}) {
                SCOPED_TRACE(::testing::Message() << "innerRadius=" << innerRadius);
                PolySoup nested;
                addCube(nested, 10.0f);
                addCube(nested, innerRadius);
                ShrinkWrap<FloatGrid> sw(std::move(nested), 1.0f, halfWidth);
                const auto actual = sw.offset(1.0f, conservative);
                ASSERT_FALSE(actual->empty());
                EXPECT_EQ(actual->getGridClass(), GRID_LEVEL_SET);
                EXPECT_FLOAT_EQ(actual->background(), halfWidth);

                // Filling the buried shell must preserve the samples defining
                // the outer zero surface, including rounded edges and corners.
                for (auto it = surface->cbeginValueOn(); it; ++it) {
                    const Coord ijk = it.getCoord();
                    EXPECT_EQ(actual->tree().getValue(ijk), expected->tree().getValue(ijk))
                        << "surface sample=" << ijk;
                }

                // The nearest outer face is at least six voxels away, even
                // before adding the offset radius. These samples must therefore
                // be inactive and clamped to the negative background value.
                for (const Coord& ijk : {Coord(0), Coord(4, 0, 0), Coord(-4, 0, 0)}) {
                    SCOPED_TRACE(::testing::Message() << "sample=" << ijk);
                    ASSERT_FLOAT_EQ(expected->tree().getValue(ijk), -halfWidth);
                    ASSERT_FALSE(expected->tree().isValueOn(ijk));
                    EXPECT_FLOAT_EQ(actual->tree().getValue(ijk), -halfWidth);
                    EXPECT_FALSE(actual->tree().isValueOn(ijk));
                }
            }
        }
    }
}// ShrinkWrapNestedShellInterior

// Exercises the vdb_tool "-shrinkwrap" action end-to-end: the deprecated
// "-soup2ls"/"-soup2sdf" aliases (with their one-line deprecation warning),
// the "levels" LOD-selection option, and the sibling "-mesh2offset" action
// (which also builds on ShrinkWrap<GridT> internally).
TEST_F(Test_vdb_tool, ActionShrinkWrap)
{
    using namespace openvdb::vdb_tool;

    std::remove("data/shrinkwrap_out.vdb");
    std::remove("data/shrinkwrap_lod.vdb");
    std::remove("data/shrinkwrap_offset.vdb");
    std::remove("data/shrinkwrap_offset_dep.vdb");
    std::remove("data/shrinkwrap_dep.vdb");
    std::remove("data/shrinkwrap_nowarn.vdb");

    // Default threshold seeding: this threshold selects only the finest offset.
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere r=1 dim=32 -ls2mesh"
                          " -shrinkwrap voxel=0.2 width=3 thres=0.4 barrier=true levels=* name=out"
                          " -write data/shrinkwrap_out.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    {
      openvdb::io::File f("data/shrinkwrap_out.vdb");
      f.open();
      const auto grids = f.getGrids();
      f.close();
      ASSERT_TRUE(grids != nullptr);
      ASSERT_EQ(grids->size(), size_t(1));
      auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(grids->front());
      ASSERT_TRUE(grid != nullptr);
      EXPECT_EQ(grid->getGridClass(), openvdb::GRID_LEVEL_SET);
      EXPECT_GT(grid->activeVoxelCount(), openvdb::Index64(0));
    }
    std::remove("data/shrinkwrap_out.vdb");

    // Disable threshold seeding to output the full refined hierarchy with levels="*".
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere r=1 dim=32 -ls2mesh"
                          " -shrinkwrap voxel=0.2 width=3 thresSeed=false levels=* name=lod"
                          " -write data/shrinkwrap_lod.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    {
      openvdb::io::File f("data/shrinkwrap_lod.vdb");
      f.open();
      const auto grids = f.getGrids();
      f.close();
      ASSERT_TRUE(grids != nullptr);
      EXPECT_GT(grids->size(), size_t(1));
      for (const auto &g : *grids) EXPECT_EQ(g->getName().rfind("lod_", 0), size_t(0));
    }
    std::remove("data/shrinkwrap_lod.vdb");

    // Sibling action -mesh2offset (formerly -soup2offset), unaffected by the
    // ShrinkWrap rename other than internally using ShrinkWrap<GridT> instead
    // of PolySoupToLevelSet<GridT>.
    EXPECT_NO_THROW({
      auto args = getArgs("vdb_tool -quiet -sphere r=1 dim=32 -ls2mesh"
                          " -mesh2offset voxel=0.2 width=3"
                          " -write data/shrinkwrap_offset.vdb");
      Tool tool(int(args.size()), args.data());
      tool.run();
    });
    std::remove("data/shrinkwrap_offset.vdb");

    // Deprecated alias -soup2offset: still works and prints a one-line
    // warning pointing at -mesh2offset.
    {
      std::ostringstream oss;
      auto *old = std::cerr.rdbuf(oss.rdbuf());
      EXPECT_NO_THROW({
        auto args = getArgs("vdb_tool -quiet -sphere r=1 dim=32 -ls2mesh"
                            " -soup2offset voxel=0.2 width=3"
                            " -write data/shrinkwrap_offset_dep.vdb");
        Tool tool(int(args.size()), args.data());
        tool.run();
      });
      std::cerr.rdbuf(old);
      EXPECT_NE(oss.str().find("deprecated"), std::string::npos);
      EXPECT_NE(oss.str().find("-mesh2offset"), std::string::npos);
    }
    std::remove("data/shrinkwrap_offset_dep.vdb");

    // Deprecated alias -soup2ls: still works and prints a one-line warning
    // (to std::cerr) pointing at -shrinkwrap.
    {
      std::ostringstream oss;
      auto *old = std::cerr.rdbuf(oss.rdbuf());
      EXPECT_NO_THROW({
        auto args = getArgs("vdb_tool -quiet -sphere r=1 dim=32 -ls2mesh"
                            " -soup2ls voxel=0.2 width=3"
                            " -write data/shrinkwrap_dep.vdb");
        Tool tool(int(args.size()), args.data());
        tool.run();
      });
      std::cerr.rdbuf(old);
      EXPECT_NE(oss.str().find("deprecated"), std::string::npos);
      EXPECT_NE(oss.str().find("-shrinkwrap"), std::string::npos);
    }
    std::remove("data/shrinkwrap_dep.vdb");

    // The canonical -shrinkwrap name prints no deprecation warning.
    {
      std::ostringstream oss;
      auto *old = std::cerr.rdbuf(oss.rdbuf());
      EXPECT_NO_THROW({
        auto args = getArgs("vdb_tool -quiet -sphere r=1 dim=32 -ls2mesh"
                            " -shrinkwrap voxel=0.2 width=3"
                            " -write data/shrinkwrap_nowarn.vdb");
        Tool tool(int(args.size()), args.data());
        tool.run();
      });
      std::cerr.rdbuf(old);
      EXPECT_EQ(oss.str().find("deprecated"), std::string::npos);
    }
    std::remove("data/shrinkwrap_nowarn.vdb");
}// ActionShrinkWrap

TEST_F(Test_vdb_tool, ActionFailureStatus)
{
    bool success = true;
    const auto out = runCapturingClog(
        "vdb_tool -quiet -read data/nonexistent_failure_test.vdb -eval continued", &success);
    EXPECT_FALSE(success);
    EXPECT_NE(std::string::npos, out.find("continued"));
    EXPECT_THROW(runCapturingClog(
        "vdb_tool -quiet -errorOnWarning -read data/nonexistent_failure_test.vdb"),
        std::invalid_argument);

    for (const std::string scope : {"-if missing>0", "-files data/nonexistent_failure_dir",
                                    "-for i=0", "-switch {$missing}", "-case key=x"}) {
        EXPECT_THROW(runCapturingClog("vdb_tool -quiet " + scope + " -eval body -end"),
                     std::invalid_argument) << scope;
    }
}

TEST_F(Test_vdb_tool, ShrinkWrapInvalidParametersPreserveMesh)
{
    using namespace openvdb::vdb_tool;
    const std::string input = "vdb_tool -quiet -sphere dim=16 -ls2mesh";
    bool success = false;
    runCapturingClog(input + " -write data/shrinkwrap_input.geo", &success);
    ASSERT_TRUE(success);
    Geometry expected;
    expected.read("data/shrinkwrap_input.geo");
    ASSERT_GT(expected.vtxCount(), size_t(0));

    for (const std::string keep : {"false", "true"}) {
        for (const std::string options : {"voxel=0.2 thres=-1", "voxel=0.2 thres=nan",
                                         "voxel=0.2 thres=inf", "voxel=0.2 thresSeed=false erode=0",
                                         "voxel=0.2 thresSeed=false erode=-1", "voxel=-0.2",
                                         "voxel=nan", "voxel=0.2 width=0", "voxel=0.2 width=-1"}) {
            SCOPED_TRACE(options + ", keep=" + keep);
            std::remove("data/shrinkwrap_recovered.geo");
            const auto output = runCapturingClog(input +
                " -shrinkwrap keep=" + keep + " " + options +
                " -eval str=grids:{gridCount},meshes:{geomCount}"
                " -write data/shrinkwrap_recovered.geo", &success);
            EXPECT_FALSE(success);
            EXPECT_NE(output.find("grids:0,meshes:1"), std::string::npos) << output;
            Geometry actual;
            ASSERT_NO_THROW(actual.read("data/shrinkwrap_recovered.geo"));
            EXPECT_EQ(actual.vtx(), expected.vtx());
            EXPECT_EQ(actual.tri(), expected.tri());
            EXPECT_EQ(actual.quad(), expected.quad());
            EXPECT_EQ(actual.bbox(), expected.bbox());
        }

        // Failures after the mesh is handed over (here an invalid output level)
        // consume it when keep=false, leaving no emptied mesh on the stack, and
        // leave it intact when keep=true.
        for (const std::string options : {"voxel=0.2 levels=9"}) {
            SCOPED_TRACE(options + ", keep=" + keep);
            std::remove("data/shrinkwrap_recovered.geo");
            const auto output = runCapturingClog(input + " -shrinkwrap keep=" + keep + " " +
                options + " -eval str=grids:{gridCount},meshes:{geomCount}" +
                (keep == "true" ? " -write data/shrinkwrap_recovered.geo" : ""), &success);
            EXPECT_FALSE(success);
            EXPECT_NE(output.find(keep == "true" ? "grids:0,meshes:1" : "grids:0,meshes:0"),
                      std::string::npos) << output;
            if (keep == "true") {
                Geometry actual;
                ASSERT_NO_THROW(actual.read("data/shrinkwrap_recovered.geo"));
                EXPECT_EQ(actual.vtx(), expected.vtx());
                EXPECT_EQ(actual.quad(), expected.quad());
            }
        }

        // The erosion budget remains ignored when threshold seeding is enabled.
        const auto output = runCapturingClog(input +
            " -shrinkwrap voxel=0.2 erode=0 keep=" + keep +
            " -eval str=grids:{gridCount},meshes:{geomCount}", &success);
        EXPECT_TRUE(success);
        EXPECT_NE(output.find(keep == "true" ? "grids:1,meshes:1" : "grids:1,meshes:0"),
                  std::string::npos) << output;
    }
    std::remove("data/shrinkwrap_input.geo");
    std::remove("data/shrinkwrap_recovered.geo");
}

TEST_F(Test_vdb_tool, FailedActionsPreserveStack)
{
    using namespace openvdb::vdb_tool;
    std::vector<std::string> failures = {
        "-write data/nonexistent_failure_dir/out.vdb bits=16",
        "-write data/nonexistent_failure_dir/out.vdb vdb=0 bits=16",
        "-write data/failure_unused.vdb codec=invalid",
        "-forOnValues v+missing keep=true",
        "-forOnValues v+missing keep=false"
    };
#ifdef VDB_TOOL_USE_NANO
    failures.push_back("-write data/nonexistent_failure_dir/out.nvdb");
#endif
    for (const auto &failure : failures) {
        bool success = true;
        const auto out = runCapturingClog(
            "vdb_tool -quiet -sphere dim=16 name=original " + failure +
            " -eval str=count:{gridCount},name:{0:gridName}"
            " -write data/recovered.vdb", &success);
        EXPECT_FALSE(success) << failure;
        EXPECT_NE(std::string::npos, out.find("count:1,name:original")) << out;
        openvdb::io::File file("data/recovered.vdb");
        file.open();
        auto grids = file.getGrids();
        ASSERT_EQ(1u, grids->size());
        EXPECT_EQ("original", grids->front()->getName());
        EXPECT_FALSE(grids->front()->saveFloatAsHalf());
        file.close();
        std::remove("data/recovered.vdb");
    }
}

TEST_F(Test_vdb_tool, CsgRebuiltResults)
{
    using namespace openvdb;
    auto readGrid = [](const std::string &path) {
        io::File file(path);
        file.open();
        return gridPtrCast<FloatGrid>(file.readGrid(file.beginName().gridName()));
    };
    for (const std::string action : {"union", "intersection", "difference"}) {
        for (const std::string voxel : {"0.25", "0.5"}) {
            for (const std::string rebuild : {"false", "true"}) {
                SCOPED_TRACE(action + ", voxel=" + voxel + ", rebuild=" + rebuild);
                const std::string cmd = "vdb_tool -quiet -sphere radius=1 voxel=0.25 name=A"
                    " -sphere radius=1 center=1,0,0 name=B voxel=" + voxel +
                    " -" + action + " vdb=0,1 rebuild=" + rebuild;
                bool success = false;
                runCapturingClog(cmd + " keep=false -write data/csg_inplace.vdb", &success);
                ASSERT_TRUE(success);
                runCapturingClog(cmd + " keep=true -write data/csg_copy.vdb vdb=0", &success);
                ASSERT_TRUE(success);
                const auto actual = readGrid("data/csg_inplace.vdb");
                const auto expected = readGrid("data/csg_copy.vdb");
                ASSERT_TRUE(actual && expected);
                EXPECT_EQ(action + "_B", actual->getName());
                EXPECT_EQ(expected->transform(), actual->transform());
                EXPECT_EQ(expected->activeVoxelCount(), actual->activeVoxelCount());
                EXPECT_EQ(expected->evalActiveVoxelBoundingBox(), actual->evalActiveVoxelBoundingBox());
                const auto acc = actual->getConstAccessor();
                for (auto it = expected->cbeginValueOn(); it; ++it) {
                    EXPECT_NEAR(*it, acc.getValue(it.getCoord()), 1.0e-5f);
                }
            }
        }
    }
    std::remove("data/csg_inplace.vdb");
    std::remove("data/csg_copy.vdb");
}

TEST_F(Test_vdb_tool, ConfigExpressionComments)
{
    using namespace openvdb::vdb_tool;
    const std::string path = "data/expression_comments.txt";
    {
        std::ofstream file(path);
        file << "vdb_tool " << Tool::version() << "\n"
                "% full-line comment\n"
                "calc n = 5 % 2 # inline comment\n"
                "eval {$n}\n"
                "for i=3,0,-1\n"
                "  eval value:{$i},counter:{$#i} # loop counter\n"
                "end\n"
                "calc m = 7 % \\\n"
                "# comment between continued lines\n"
                "  3\n"
                "eval {$m}\n";
    }
    bool success = false;
    const auto out = runCapturingClog("vdb_tool -quiet -config " + path, &success);
    EXPECT_TRUE(success);
    EXPECT_EQ("1.000000\nvalue:3,counter:0\nvalue:2,counter:1\nvalue:1,counter:2\n1.000000\n", out);
    EXPECT_EQ("eval {$#i} ", stripConfigComment("eval {$#i} # comment"));
    EXPECT_EQ("eval '{a#b}' ", stripConfigComment("eval '{a#b}' # comment"));
    std::remove(path.c_str());
}

TEST_F(Test_vdb_tool, LoopProgress)
{
    EXPECT_EQ("3\n2\n1\n", runCapturingClog("vdb_tool -quiet -for i=3,0,-1 -eval {$i} -end"));
    EXPECT_EQ("1.000000\n0.500000\n", runCapturingClog(
        "vdb_tool -quiet -for i=1,0,-0.5 -eval {$i} -end"));
    EXPECT_EQ("", runCapturingClog("vdb_tool -quiet -for i=0,0 -eval unexpected -end"));
    // Advancing beyond an int endpoint must terminate without signed overflow.
    EXPECT_EQ("2147483646\n", runCapturingClog(
        "vdb_tool -quiet -for i=2147483646,2147483647,2 -eval {$i} -end"));
    EXPECT_EQ("-2147483647\n", runCapturingClog(
        "vdb_tool -quiet -for i=-2147483647,-2147483648,-2 -eval {$i} -end"));
    // A loop body may move the loop variable backward, e.g. to retry an iteration.
    EXPECT_EQ("0\n1\n1\n2\n", runCapturingClog("vdb_tool -quiet -eval {0:@r} -for i=0,3 -eval {$i}"
        " -if {$i:$r:+:1:==} -eval {$i:1:-:@i} -eval {1:@r} -end -end"));
    for (const std::string range : {"0,2,0", "0,2,-1", "2,0,1", "0,inf,1",
                                    "0,2,nan", "16777216,16777220,0.5"}) {
        EXPECT_THROW(runCapturingClog("vdb_tool -quiet -for i=" + range + " -end"),
                     std::invalid_argument) << range;
    }
}

TEST_F(Test_vdb_tool, MalformedPly)
{
    using openvdb::vdb_tool::Geometry;
    const std::string ascii = "ply\nformat ascii 1.0\n";
    const std::string coords = "property float x\nproperty float y\nproperty float z\n";
    const std::string face = "element face 1\nproperty list uchar int vertex_indices\nend_header\n";
    const std::vector<std::string> malformed = {
        ascii + "element vertex 1\nproperty float x\n",
        ascii + "element vertex\n",
        ascii + "element vertex -1\n",
        ascii + "element vertex 2147483648\n",
        ascii + "element vertex 1\nproperty float x\nend_header\n",
        ascii + "element vertex 1\n" + coords + "end_header\n0 0\n",
        ascii + "element vertex 1\n" + coords + face + "0 0 0\n3 0 0\n",
        ascii + "element vertex 1\n" + coords + face + "0 0 0\n3 0 0 1\n",
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n" + coords + "end_header\n"
    };
    for (const auto &data : malformed) {
        Geometry geometry;
        std::istringstream input(data);
        EXPECT_THROW(geometry.readPLY(input), std::exception) << data;
    }
    Geometry source;
    source.vtx() = {openvdb::Vec3s(0,0,0), openvdb::Vec3s(1,0,0), openvdb::Vec3s(0,1,0)};
    source.tri().emplace_back(0,1,2);
    std::ostringstream binary;
    source.writePLY(binary, false);
    const auto data = binary.str();
    for (const size_t missing : {size_t(1), size_t(8), size_t(14)}) {
        Geometry geometry;
        std::istringstream input(data.substr(0, data.size() - missing));
        EXPECT_THROW(geometry.readPLY(input), std::invalid_argument);
    }
    for (const int count : {0, 255}) {
        auto invalid = data;
        invalid[invalid.size() - 13] = static_cast<char>(count);// uchar before 3 int indices
        Geometry geometry;
        std::istringstream input(invalid);
        EXPECT_THROW(geometry.readPLY(input), std::invalid_argument);
    }

    // PLY permits packed records whose doubles are not naturally aligned.
    std::ostringstream packed;
    packed << "ply\nformat binary_"
           << (openvdb::vdb_tool::isLittleEndian() ? "little" : "big")
           << "_endian 1.0\nelement vertex 1\nproperty uchar red\n"
              "property double x\nproperty double y\nproperty double z\nend_header\n";
    packed.put(char(127));
    const double position[] = {1.25, 2.5, 3.75};
    packed.write(reinterpret_cast<const char*>(position), sizeof(position));
    Geometry geometry;
    std::istringstream input(packed.str());
    ASSERT_NO_THROW(geometry.readPLY(input));
    ASSERT_EQ(1u, geometry.vtxCount());
    EXPECT_EQ(openvdb::Vec3s(1.25f, 2.5f, 3.75f), geometry.vtx()[0]);

    // Binary int32 coordinates are converted rather than reinterpreted as floats,
    // both for the packed x,y,z layout and with additional properties.
    for (const bool extra : {false, true}) {
        std::ostringstream ints;
        ints << "ply\nformat binary_"
             << (openvdb::vdb_tool::isLittleEndian() ? "little" : "big")
             << "_endian 1.0\nelement vertex 1\n"
             << (extra ? "property uchar red\n" : "")
             << "property int x\nproperty int32 y\nproperty int z\nend_header\n";
        if (extra) ints.put(char(127));
        const int32_t ijk[] = {-3, 4, 70000};
        ints.write(reinterpret_cast<const char*>(ijk), sizeof(ijk));
        Geometry intGeometry;
        std::istringstream intInput(ints.str());
        ASSERT_NO_THROW(intGeometry.readPLY(intInput)) << extra;
        ASSERT_EQ(1u, intGeometry.vtxCount());
        EXPECT_EQ(openvdb::Vec3s(-3.0f, 4.0f, 70000.0f), intGeometry.vtx()[0]) << extra;
    }
}

TEST_F(Test_vdb_tool, LogPreservesStdout)
{
    using namespace openvdb::vdb_tool;
    for (const bool tee : {false, true}) {
        const std::string path = "data/diagnostics.log";
        std::ostringstream output;
        auto *old = std::cout.rdbuf(output.rdbuf());
        {
            auto args = getArgs("vdb_tool -quiet");
            Tool tool(int(args.size()), args.data());
            for (auto *arg : args) delete[] arg;
            tool.startLog(path, false, tee);
            EXPECT_EQ(output.rdbuf(), std::cout.rdbuf());
            std::cout << "binary-data";
            std::clog << "diagnostic-message\n";
        }
        std::cout.rdbuf(old);
        EXPECT_EQ("binary-data", output.str());
        const auto log = readFileToString(path);
        EXPECT_NE(std::string::npos, log.find("diagnostic-message"));
        EXPECT_EQ(std::string::npos, log.find("binary-data"));
        std::remove(path.c_str());
    }
}

namespace {

struct CliTempDir {
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("vdb_tool_cli_" + openvdb::vdb_tool::uuid());
    CliTempDir() {
        if (!std::filesystem::create_directory(path))
            throw std::runtime_error("Cannot create a unique CLI test directory");
    }
    ~CliTempDir() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

struct CliResult {
    int exitCode = -1;// signals and abnormal termination must not count as ordinary errors
    bool timedOut = false;
    std::string output, error;
};

// Launch the actual executable without a shell. File-backed streams preserve
// binary output and avoid pipe-buffer deadlocks. Every child is waited on and
// killed on timeout, so a CLI regression cannot hang the unit-test process.
CliResult runCli(const std::vector<std::string>& args, const std::string& input = {},
                 std::chrono::milliseconds timeout = std::chrono::seconds(15))
{
    CliTempDir dir;
    const auto inPath = dir.path / "stdin.bin", outPath = dir.path / "stdout.bin",
               errPath = dir.path / "stderr.txt";
    {
        std::ofstream stream(inPath, std::ios::binary);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.write(input.data(), static_cast<std::streamsize>(input.size()));
        stream.close();
    }
    // A deleter struct avoids decltype(&std::fclose), which drops glibc's nonnull attribute (-Wignored-attributes)
    struct FileCloser { void operator()(FILE *f) const { std::fclose(f); } };
    using File = std::unique_ptr<FILE, FileCloser>;
    File in(std::fopen(inPath.string().c_str(), "rb"));
    File out(std::fopen(outPath.string().c_str(), "wb"));
    File err(std::fopen(errPath.string().c_str(), "wb"));
    if (!in || !out || !err) throw std::runtime_error("Cannot open CLI test streams");
    CliResult result;

#if defined(_WIN32)
    // Quote according to the Windows CRT argv rules, including trailing backslashes.
    auto quote = [](const std::string& arg) {
        std::string value = "\"";
        size_t slashes = 0;
        for (char c : arg) {
            if (c == '\\') { ++slashes; continue; }
            value.append(c == '"' ? 2 * slashes + 1 : slashes, '\\');
            slashes = 0;
            value += c;
        }
        value.append(2 * slashes, '\\');
        return value + '"';
    };
    std::string command = quote(VDB_TOOL_TEST_EXECUTABLE);
    for (const auto& arg : args) command += " " + quote(arg);
    STARTUPINFOA startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(in.get())));
    startup.hStdOutput = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(out.get())));
    startup.hStdError = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(err.get())));
    for (HANDLE handle : {startup.hStdInput, startup.hStdOutput, startup.hStdError}) {
        if (!SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT))
            throw std::runtime_error("Cannot inherit CLI test streams");
    }
    PROCESS_INFORMATION process{};
    if (!CreateProcessA(VDB_TOOL_TEST_EXECUTABLE, command.data(), nullptr, nullptr,
                        TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process))
        throw std::runtime_error("Cannot launch vdb_tool: " + std::to_string(GetLastError()));
    CloseHandle(process.hThread);
    const DWORD wait = WaitForSingleObject(process.hProcess, static_cast<DWORD>(timeout.count()));
    if (wait != WAIT_OBJECT_0) {
        result.timedOut = wait == WAIT_TIMEOUT;
        TerminateProcess(process.hProcess, 1);
        WaitForSingleObject(process.hProcess, INFINITE);
    }
    DWORD code = 0;
    const bool gotCode = GetExitCodeProcess(process.hProcess, &code) != 0;
    CloseHandle(process.hProcess);
    if (wait == WAIT_FAILED || !gotCode) throw std::runtime_error("Cannot wait for vdb_tool");
    if (!result.timedOut && code <= INT_MAX) result.exitCode = static_cast<int>(code);
#else
    // Build argv before fork: only async-signal-safe calls are made in the child,
    // since earlier tests may already have started TBB worker threads.
    std::string executable = VDB_TOOL_TEST_EXECUTABLE;
    std::vector<char*> argv{executable.data()};
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    const int inFd = fileno(in.get()), outFd = fileno(out.get()), errFd = fileno(err.get());
    const pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("Cannot fork vdb_tool");
    if (pid == 0) {
        if (dup2(inFd, STDIN_FILENO) == -1 || dup2(outFd, STDOUT_FILENO) == -1 ||
            dup2(errFd, STDERR_FILENO) == -1) _exit(127);
        execv(argv[0], argv.data());
        _exit(127);
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    int status = 0;
    for (;;) {
        const pid_t waited = waitpid(pid, &status, WNOHANG);
        if (waited == pid) break;
        if (waited < 0 && errno != EINTR) throw std::runtime_error("Cannot wait for vdb_tool");
        if (std::chrono::steady_clock::now() >= deadline) {
            result.timedOut = true;
            kill(pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!result.timedOut && WIFEXITED(status)) result.exitCode = WEXITSTATUS(status);
#endif
    in.reset();
    out.reset();
    err.reset();
    result.output = openvdb::vdb_tool::readFileToString(outPath.string());
    result.error = openvdb::vdb_tool::readFileToString(errPath.string());
    // Normalize diagnostics across platforms, leaving binary stdout unchanged.
    for (size_t pos = 0; (pos = result.error.find("\r\n", pos)) != std::string::npos; ++pos)
        result.error.erase(pos, 1);
    return result;
}

} // namespace

TEST_F(Test_vdb_tool, CliFilesLoopInvalidPaths)
{
    CliTempDir dir;
    const auto empty = dir.path / "empty";
    const auto populated = dir.path / "populated";
    ASSERT_TRUE(std::filesystem::create_directory(empty));
    ASSERT_TRUE(std::filesystem::create_directory(populated));
    const auto regularFile = populated / "not a directory.txt";
    {
        std::ofstream file(regularFile);
        ASSERT_TRUE(file.is_open());
        file << "test";
    }
    for (const std::string recursive : {"false", "true"}) {
        for (const auto& invalid : {dir.path / "missing", regularFile}) {
            const std::string afterPopulated = populated.string() + "," + invalid.string();
            for (const auto& paths : {invalid.string(), empty.string() + "," + invalid.string(),
                                      afterPopulated}) {
                SCOPED_TRACE(paths + ", recursive=" + recursive);
                const auto result = runCli({"-quiet", "-files", paths, "recursive=" + recursive,
                                            "-eval", "BODY", "-end", "-eval", "AFTER"});
                ASSERT_FALSE(result.timedOut);
                EXPECT_EQ(1, result.exitCode) << result.error;
                EXPECT_NE(std::string::npos, result.error.find("is not a directory")) << result.error;
                EXPECT_NE(std::string::npos, result.error.find(invalid.string())) << result.error;
                EXPECT_EQ(std::string::npos, result.error.find("AFTER")) << result.error;
                if (paths == afterPopulated) {
                    EXPECT_EQ(0u, result.error.find("BODY\n")) << result.error;
                } else {
                    EXPECT_EQ(std::string::npos, result.error.find("BODY")) << result.error;
                }
            }
        }
    }
}

TEST_F(Test_vdb_tool, CliFailures)
{
    CliTempDir dir;
    const std::string literal = "literal \"quotes\" & trailing\\";
    const auto echoed = runCli({"-quiet", "-eval", "str=" + literal});
    ASSERT_FALSE(echoed.timedOut);
    EXPECT_EQ(0, echoed.exitCode) << echoed.error;
    EXPECT_EQ(literal + "\n", echoed.error);
    const auto missing = (dir.path / "missing.vdb").string();
    const auto continued = runCli({"-quiet", "-read", missing, "-eval", "CONTINUED"});
    ASSERT_FALSE(continued.timedOut);
    EXPECT_EQ(1, continued.exitCode) << continued.error;
    EXPECT_NE(std::string::npos, continued.error.find("CONTINUED"));

    const std::vector<std::vector<std::string>> failures = {
        {"-quiet", "-errorOnWarning", "-read", missing, "-eval", "BODY"},
        {"-quiet", "-if", "undefinedVariable > 0", "-eval", "BODY", "-end"},
        {"-quiet", "-files", (dir.path / "missing-directory").string(), "-eval", "BODY", "-end"},
        {"-quiet", "-for", "i=0,2,0", "-end"},
        {"-quiet", "-for", "i=16777216,16777220,0.5", "-end"},
        {"-quiet", "-for", "i=0,2", "-if", "missing > 0", "-eval", "BODY", "-end", "-end"},
        {"-quiet", "-errorOnWarning", "-for", "i=0,2", "-read", missing, "-end"}
    };
    for (const auto& args : failures) {
        const auto result = runCli(args);
        ASSERT_FALSE(result.timedOut);
        EXPECT_EQ(1, result.exitCode) << result.error;
        EXPECT_EQ(std::string::npos, result.error.find("BODY")) << result.error;
    }
    const auto descending = runCli({"-quiet", "-for", "i=3,0,-1", "-eval", "{$i}", "-end"});
    ASSERT_FALSE(descending.timedOut);
    EXPECT_EQ(0, descending.exitCode) << descending.error;
    EXPECT_EQ("3\n2\n1\n", descending.error);

    const auto ply = dir.path / "truncated.ply";
    {
        std::ofstream file(ply);
        file << "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n";
    }
    const auto truncated = runCli({"-quiet", "-read", ply.string()});
    ASSERT_FALSE(truncated.timedOut);
    EXPECT_EQ(1, truncated.exitCode) << truncated.error;
}

TEST_F(Test_vdb_tool, CliBinaryStreams)
{
    using namespace openvdb;
    initialize();
    // Text-mode input can translate CRLF or stop at Ctrl-Z; output can expand LF.
    const std::string marker = "LF\nCRLF\r\n\x1a" "after ctrl-z";
    auto grid = FloatGrid::create();
    grid->setName("binary_io");
    grid->insertMeta("marker", StringMetadata(marker));
    grid->tree().setValue(Coord(1, 2, 3), 3.25f);
    std::ostringstream binary;
    io::Stream stream(binary);
    stream.setCompression(io::COMPRESS_NONE);
    stream.write(GridPtrVec{grid});
    ASSERT_NE(std::string::npos, binary.str().find(marker));

    CliTempDir dir;
    const auto path = (dir.path / "binary.vdb").string();
    const auto reader = runCli({"-quiet", "-read", "stdin.vdb", "-write", path}, binary.str());
    ASSERT_FALSE(reader.timedOut);
    ASSERT_EQ(0, reader.exitCode) << reader.error;

    // Validate stdin independently, so a second text-mode stream cannot hide corruption.
    io::File file(path);
    file.open();
    const auto fromFile = gridPtrCast<FloatGrid>(file.readGrid("binary_io"));
    ASSERT_TRUE(fromFile);
    EXPECT_EQ(marker, fromFile->metaValue<std::string>("marker"));
    EXPECT_EQ(3.25f, fromFile->tree().getValue(Coord(1, 2, 3)));
    file.close();

    const auto writer = runCli({"-quiet", "-read", path, "-write", "stdout.vdb"});
    ASSERT_FALSE(writer.timedOut);
    ASSERT_EQ(0, writer.exitCode) << writer.error;
    EXPECT_NE(std::string::npos, writer.output.find(marker));
    std::istringstream input(writer.output);
    GridPtrVecPtr grids;
    ASSERT_NO_THROW({
        io::Stream outputStream(input);
        grids = outputStream.getGrids();
    });
    ASSERT_TRUE(grids);
    ASSERT_EQ(1u, grids->size());
    const auto fromStdout = gridPtrCast<FloatGrid>(grids->front());
    ASSERT_TRUE(fromStdout);
    EXPECT_EQ(marker, fromStdout->metaValue<std::string>("marker"));
    EXPECT_EQ(3.25f, fromStdout->tree().getValue(Coord(1, 2, 3)));
}

TEST_F(Test_vdb_tool, CliOffCrlfInput)
{
    const auto result = runCli({"-quiet", "-read", "stdin.off", "-write", "stdout.obj"},
        "OFF\r\n3 1 0\r\n0 0 0\r\n1 0 0\r\n0 1 0\r\n3 0 1 2\r\n");
    ASSERT_FALSE(result.timedOut);
    ASSERT_EQ(0, result.exitCode) << result.error;
    openvdb::vdb_tool::Geometry geometry;
    std::istringstream input(result.output);
    ASSERT_NO_THROW(geometry.readOBJ(input));
    ASSERT_EQ(3u, geometry.vtxCount());
    ASSERT_EQ(1u, geometry.triCount());
    EXPECT_EQ(openvdb::Vec3f(0, 0, 0), geometry.vtx()[0]);
    EXPECT_EQ(openvdb::Vec3f(1, 0, 0), geometry.vtx()[1]);
    EXPECT_EQ(openvdb::Vec3f(0, 1, 0), geometry.vtx()[2]);
    EXPECT_EQ(openvdb::Vec3I(0, 1, 2), geometry.tri()[0]);
}

TEST_F(Test_vdb_tool, OffBlankLinesAndTruncation)
{
    using openvdb::vdb_tool::Geometry;
    {// blank CRLF lines, as delivered by binary stdin on Windows, and indented comments
        Geometry geometry;
        std::istringstream input("OFF\r\n\r\n3 1 0\r\n\r\n0 0 0\r\n  # comment\r\n1 0 0\r\n"
                                 "0 1 0\r\n \t\r\n3 0 1 2\r\n\r\n");
        ASSERT_NO_THROW(geometry.readOFF(input));
        ASSERT_EQ(3u, geometry.vtxCount());
        ASSERT_EQ(1u, geometry.triCount());
        EXPECT_EQ(openvdb::Vec3f(1, 0, 0), geometry.vtx()[1]);
        EXPECT_EQ(openvdb::Vec3I(0, 1, 2), geometry.tri()[0]);
    }
    for (const std::string data : {"OFF\n", "OFF\nx 1 0\n", "OFF\n3 1 0\n0 0 0\n1 0 0\n",
                                   "OFF\n3 1 0\n0 0 0\n1 0\n0 1 0\n3 0 1 2\n",
                                   "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n",
                                   "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1\n",
                                   "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\nx 0 1 2\n"}) {
        Geometry geometry;
        std::istringstream input(data);
        EXPECT_THROW(geometry.readOFF(input), std::invalid_argument) << data;
    }
    {// XYZ input with CRLF blank lines
        Geometry geometry;
        std::istringstream input("0 0 0\r\n\r\n1 2 3\r\n");
        ASSERT_NO_THROW(geometry.readXYZ(input));
        ASSERT_EQ(2u, geometry.vtxCount());
        EXPECT_EQ(openvdb::Vec3f(1, 2, 3), geometry.vtx()[1]);
    }
}

TEST_F(Test_vdb_tool, WriteVdbPreservesHalf)
{
    auto isHalf = [](const std::string &path) {
        openvdb::io::File file(path);
        file.open();
        auto grids = file.getGrids();
        file.close();
        EXPECT_EQ(1u, grids->size());
        return !grids->empty() && grids->front()->saveFloatAsHalf();
    };
    bool success = false;
    runCapturingClog("vdb_tool -quiet -sphere dim=16 -write bits=16 data/half_in.vdb", &success);
    ASSERT_TRUE(success);
    ASSERT_TRUE(isHalf("data/half_in.vdb"));
    // the default keeps the precision of the input grid
    runCapturingClog("vdb_tool -quiet -read data/half_in.vdb -write data/half_out.vdb", &success);
    ASSERT_TRUE(success);
    EXPECT_TRUE(isHalf("data/half_out.vdb"));
    // an explicit bit-width overrides it
    runCapturingClog("vdb_tool -quiet -read data/half_in.vdb -write bits=32 data/half_out.vdb", &success);
    ASSERT_TRUE(success);
    EXPECT_FALSE(isHalf("data/half_out.vdb"));
    runCapturingClog("vdb_tool -quiet -sphere dim=16 -write data/half_out.vdb", &success);
    ASSERT_TRUE(success);
    EXPECT_FALSE(isHalf("data/half_out.vdb"));
    runCapturingClog("vdb_tool -quiet -sphere dim=16 -write bits=8 data/half_out.vdb", &success);
    EXPECT_FALSE(success);
    std::remove("data/half_in.vdb");
    std::remove("data/half_out.vdb");
}

TEST_F(Test_vdb_tool, Sdf2UdfFailure)
{
    bool success = true;
    const auto out = runCapturingClog("vdb_tool -quiet -sphere dim=16 name=original -sdf2udf"
        " -sdf2udf keep=true -eval str=count:{gridCount},name:{0:gridName}", &success);
    EXPECT_FALSE(success);// the second -sdf2udf fails since its input is no longer a level set
    EXPECT_NE(std::string::npos, out.find("count:1,name:sdf2udf_original")) << out;
    EXPECT_THROW(runCapturingClog("vdb_tool -quiet -errorOnWarning -sdf2udf"), std::invalid_argument);
}

TEST_F(Test_vdb_tool, CliLogFatalError)
{
    CliTempDir dir;
    for (const std::string tee : {"true", "false"}) {
        const auto log = (dir.path / ("fatal " + tee + ".log")).string();
        const auto result = runCli({"-quiet", "-log", "file=" + log, "tee=" + tee, "-for", "i=0", "-end"});
        ASSERT_FALSE(result.timedOut);
        EXPECT_NE(0, result.exitCode);
        const auto text = openvdb::vdb_tool::readFileToString(log);
        EXPECT_NE(std::string::npos, text.find("ForLoop: expected two or three arguments")) << text;
        // main() still reports the error on stderr after the log is closed, exactly once
        const auto first = result.error.find("ForLoop: expected two or three arguments");
        ASSERT_NE(std::string::npos, first) << result.error;
        EXPECT_EQ(std::string::npos, result.error.find("ForLoop: expected", first + 1)) << result.error;
    }
}

TEST_F(Test_vdb_tool, CliLoggingPipeline)
{
    CliTempDir dir;
    for (const std::string tee : {"true", "false"}) {
        const auto log = (dir.path / ("stream " + tee + ".log")).string();
        const auto writer = runCli({"-quiet", "-log", "file=" + log, "tee=" + tee,
                                    "-sphere", "dim=16", "-write", "stdout.vdb"});
        ASSERT_FALSE(writer.timedOut);
        ASSERT_EQ(0, writer.exitCode) << writer.error;
        const auto reader = runCli({"-quiet", "-read", "stdin.vdb", "-eval", "{gridCount}"},
                                    writer.output);
        ASSERT_FALSE(reader.timedOut);
        EXPECT_EQ(0, reader.exitCode) << reader.error;
        EXPECT_EQ("1\n", reader.error);
        EXPECT_LT(std::filesystem::file_size(log), 4096u);// binary data must not enter the log
    }
}

TEST_F(Test_vdb_tool, CliTimeout)
{
    // Exercise the watchdog itself with a valid loop that cannot finish in time.
    const auto result = runCli({"-quiet", "-for", "i=0,2147483647", "-end"}, {},
                              std::chrono::milliseconds(100));
    EXPECT_TRUE(result.timedOut);
    EXPECT_EQ(-1, result.exitCode);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
