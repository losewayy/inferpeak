#pragma once

#include <string>
#include <string_view>

namespace inferpeak {

std::string json_escape(const std::string& text);
std::string markdown_cell(std::string_view text);

} // namespace inferpeak
