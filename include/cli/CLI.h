#ifndef CHECKSTORE_CLI_H
#define CHECKSTORE_CLI_H

#include <string>
#include <vector>
#include <cstdint>

namespace checkstore {

class CLI {
public:
    // Entry point: parse argv and dispatch to the appropriate sub-command.
    // Returns process exit code (0 = success, 1 = error).
    static int run(int argc, char* argv[]);

private:
    // Print top-level usage to stderr
    static void printUsage(const std::string& prog);

    // Sub-command handlers — each returns exit code
    static int handleSave(const std::vector<std::string>& args, const std::string& root);
    static int handleRestore(const std::vector<std::string>& args, const std::string& root);
    static int handleList(const std::vector<std::string>& args, const std::string& root);
    static int handleInfo(const std::vector<std::string>& args, const std::string& root);

    // Helper: format bytes as human-readable string (e.g. "1.23 GiB")
    static std::string formatBytes(uint64_t bytes);

    // Helper: get default root path (~/.checkstore)
    static std::string defaultRootPath();
};

} // namespace checkstore

#endif // CHECKSTORE_CLI_H
