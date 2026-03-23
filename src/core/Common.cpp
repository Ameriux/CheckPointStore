#include "core/Common.h"
#include <stdexcept>

namespace checkstore {

std::string to_string(CheckpointStatus status) {
    switch (status) {
        case CheckpointStatus::UPLOADING:  return "UPLOADING";
        case CheckpointStatus::AVAILABLE:  return "AVAILABLE";
        case CheckpointStatus::RESTORING:  return "RESTORING";
        case CheckpointStatus::FAILED:     return "FAILED";
        default: return "UNKNOWN";
    }
}

CheckpointStatus checkpoint_status_from_string(const std::string& s) {
    if (s == "UPLOADING")  return CheckpointStatus::UPLOADING;
    if (s == "AVAILABLE")  return CheckpointStatus::AVAILABLE;
    if (s == "RESTORING")  return CheckpointStatus::RESTORING;
    if (s == "FAILED")     return CheckpointStatus::FAILED;
    throw std::invalid_argument("Unknown CheckpointStatus: " + s);
}

} // namespace checkstore
