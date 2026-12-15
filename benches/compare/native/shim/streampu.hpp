//! Minimal shim so AFF3CT header-only Update_rule templates compile
//! standalone under `cc::Build` without a full StreamPU/CMake build.
#ifndef LDPC_COMPARE_STREAMPU_SHIM_HPP_
#define LDPC_COMPARE_STREAMPU_SHIM_HPP_

#include <stdexcept>
#include <string>

namespace spu
{
namespace tools
{
class invalid_argument : public std::invalid_argument
{
  public:
    invalid_argument(const std::string& /*file*/,
                     const int /*line*/,
                     const std::string& /*func*/,
                     const std::string& message = "")
      : std::invalid_argument(message)
    {
    }
};

class runtime_error : public std::runtime_error
{
  public:
    runtime_error(const std::string& /*file*/,
                  const int /*line*/,
                  const std::string& /*func*/,
                  const std::string& message = "")
      : std::runtime_error(message)
    {
    }
};

template<typename R>
inline R
div2(const R val)
{
    return static_cast<R>(val / static_cast<R>(2));
}

template<typename R>
inline R
div4(const R val)
{
    return static_cast<R>(val / static_cast<R>(4));
}

template<typename R>
inline R
div8(const R val)
{
    return static_cast<R>(val / static_cast<R>(8));
}
} // namespace tools
} // namespace spu

#endif /* LDPC_COMPARE_STREAMPU_SHIM_HPP_ */
