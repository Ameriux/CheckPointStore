#include "cli/CLI.h"
#include "core/CheckpointManager.h"
#include "core/MetadataStore.h"
#include "core/StorageEngine.h"
#include "core/CompressionEngine.h"
#include "core/Recipe.h"
#include "core/Common.h"

#include <iostream>
#include <sstream>
#include <iomanip>
#include <cstdlib>
#include <algorithm>

namespace checkstore {

// ── Helpers ────────────────────────────────────────────────

std::string CLI::defaultRootPath() {
    const char* home = std::getenv("HOME");
    if (home) {
        return std::string(home) + "/.checkstore";
    }
    return "./.checkstore";
}

std::string CLI::formatBytes(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= uint64_t(1) << 30) {
        oss << (double(bytes) / (uint64_t(1) << 30)) << " GiB";
    } else if (bytes >= uint64_t(1) << 20) {
        oss << (double(bytes) / (uint64_t(1) << 20)) << " MiB";
    } else if (bytes >= uint64_t(1) << 10) {
        oss << (double(bytes) / (uint64_t(1) << 10)) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

// ── Usage ──────────────────────────────────────────────────

void CLI::printUsage(const std::string& prog) {
    std::cerr
        << "Usage: " << prog << " [--root <path>] <command> [options]\n"
        << "\n"
        << "Commands:\n"
        << "  save     Save a checkpoint directory\n"
        << "  restore  Restore a checkpoint to a directory\n"
        << "  list     List saved checkpoints\n"
        << "  info     Show detailed info for a checkpoint\n"
        << "\n"
        << "Global options:\n"
        << "  --root <path>  Storage root directory (default: ~/.checkstore)\n"
        << "\n"
        << "Run '" << prog << " <command> --help' for command-specific help.\n";
}

// ── Entry point ────────────────────────────────────────────

int CLI::run(int argc, char* argv[]) {
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) {
        args.push_back(argv[i]);
    }

    std::string prog = args.empty() ? "checkstore" : args[0];
    std::string root = defaultRootPath();

    // Extract global --root option and find the sub-command
    std::vector<std::string> remaining;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--root" && i + 1 < args.size()) {
            root = args[++i];
        } else {
            remaining.push_back(args[i]);
        }
    }

    if (remaining.empty()) {
        printUsage(prog);
        return 1;
    }

    std::string command = remaining[0];
    std::vector<std::string> cmdArgs(remaining.begin() + 1, remaining.end());

    if (command == "save") {
        return handleSave(cmdArgs, root);
    } else if (command == "restore") {
        return handleRestore(cmdArgs, root);
    } else if (command == "list") {
        return handleList(cmdArgs, root);
    } else if (command == "info") {
        return handleInfo(cmdArgs, root);
    } else if (command == "--help" || command == "-h") {
        printUsage(prog);
        return 0;
    } else {
        std::cerr << "Error: unknown command '" << command << "'\n\n";
        printUsage(prog);
        return 1;
    }
}

// ── save ───────────────────────────────────────────────────

int CLI::handleSave(const std::vector<std::string>& args, const std::string& root) {
    std::string model, tag, path;

    for (size_t i = 0; i < args.size(); ++i) {
        if ((args[i] == "--model" || args[i] == "-m") && i + 1 < args.size()) {
            model = args[++i];
        } else if ((args[i] == "--tag" || args[i] == "-t") && i + 1 < args.size()) {
            tag = args[++i];
        } else if ((args[i] == "--path" || args[i] == "-p") && i + 1 < args.size()) {
            path = args[++i];
        } else if (args[i] == "--help" || args[i] == "-h") {
            std::cerr
                << "Usage: checkstore save --model <model> --tag <tag> --path <dir>\n"
                << "\n"
                << "Options:\n"
                << "  --model, -m  Model name\n"
                << "  --tag,   -t  Tag / version name\n"
                << "  --path,  -p  Path to checkpoint directory\n";
            return 0;
        }
    }

    if (model.empty() || tag.empty() || path.empty()) {
        std::cerr << "Error: --model, --tag, and --path are required for 'save'.\n";
        std::cerr << "Run 'checkstore save --help' for usage.\n";
        return 1;
    }

    auto meta = std::make_shared<LocalMetadataStore>(root);
    auto storage = std::make_shared<LocalStorageEngine>(root);
    auto comp = std::make_shared<IdentityCompressionEngine>();
    CheckpointManagerImpl mgr(meta, storage, comp);

    std::cout << "Saving checkpoint " << model << ":" << tag
              << " from " << path << " ..." << std::endl;

    auto result = mgr.save(model, tag, path);
    if (!result.success) {
        std::cerr << "Error: " << result.error << std::endl;
        return 1;
    }

    const auto& recipe = result.getValue();
    size_t total_chunks = 0;
    for (const auto& f : recipe.files) {
        total_chunks += f.chunks.size();
    }

    std::cout << "Done.\n"
              << "  Model:          " << recipe.model << "\n"
              << "  Tag:            " << recipe.tag << "\n"
              << "  Files:          " << recipe.files.size() << "\n"
              << "  Chunks:         " << total_chunks << "\n"
              << "  Original size:  " << formatBytes(recipe.original_size_bytes) << "\n"
              << "  Stored size:    " << formatBytes(recipe.stored_size_bytes) << "\n";
    return 0;
}

// ── restore ────────────────────────────────────────────────

int CLI::handleRestore(const std::vector<std::string>& args, const std::string& root) {
    std::string model, tag, dest;

    for (size_t i = 0; i < args.size(); ++i) {
        if ((args[i] == "--model" || args[i] == "-m") && i + 1 < args.size()) {
            model = args[++i];
        } else if ((args[i] == "--tag" || args[i] == "-t") && i + 1 < args.size()) {
            tag = args[++i];
        } else if ((args[i] == "--dest" || args[i] == "-d") && i + 1 < args.size()) {
            dest = args[++i];
        } else if (args[i] == "--help" || args[i] == "-h") {
            std::cerr
                << "Usage: checkstore restore --model <model> --tag <tag> --dest <dir>\n"
                << "\n"
                << "Options:\n"
                << "  --model, -m  Model name\n"
                << "  --tag,   -t  Tag / version name\n"
                << "  --dest,  -d  Destination directory for restored files\n";
            return 0;
        }
    }

    if (model.empty() || tag.empty() || dest.empty()) {
        std::cerr << "Error: --model, --tag, and --dest are required for 'restore'.\n";
        std::cerr << "Run 'checkstore restore --help' for usage.\n";
        return 1;
    }

    auto meta = std::make_shared<LocalMetadataStore>(root);
    auto storage = std::make_shared<LocalStorageEngine>(root);
    auto comp = std::make_shared<IdentityCompressionEngine>();
    CheckpointManagerImpl mgr(meta, storage, comp);

    std::cout << "Restoring checkpoint " << model << ":" << tag
              << " to " << dest << " ..." << std::endl;

    auto result = mgr.restore(model, tag, dest);
    if (!result.success) {
        std::cerr << "Error: " << result.error << std::endl;
        return 1;
    }

    std::cout << "Done. Files restored to " << dest << std::endl;
    return 0;
}

// ── list ───────────────────────────────────────────────────

int CLI::handleList(const std::vector<std::string>& args, const std::string& root) {
    std::optional<std::string> model;

    for (size_t i = 0; i < args.size(); ++i) {
        if ((args[i] == "--model" || args[i] == "-m") && i + 1 < args.size()) {
            model = args[++i];
        } else if (args[i] == "--help" || args[i] == "-h") {
            std::cerr
                << "Usage: checkstore list [--model <model>]\n"
                << "\n"
                << "Options:\n"
                << "  --model, -m  Filter by model name (optional)\n";
            return 0;
        }
    }

    auto meta = std::make_shared<LocalMetadataStore>(root);
    auto storage = std::make_shared<LocalStorageEngine>(root);
    auto comp = std::make_shared<IdentityCompressionEngine>();
    CheckpointManagerImpl mgr(meta, storage, comp);

    auto result = mgr.list(model);
    if (!result.success) {
        std::cerr << "Error: " << result.error << std::endl;
        return 1;
    }

    const auto& recipes = result.getValue();
    if (recipes.empty()) {
        std::cout << "No checkpoints found." << std::endl;
        return 0;
    }

    // Table header
    std::cout << std::left
              << std::setw(20) << "MODEL"
              << std::setw(20) << "TAG"
              << std::setw(14) << "STATUS"
              << std::setw(8)  << "FILES"
              << std::setw(10) << "CHUNKS"
              << std::setw(14) << "ORIGINAL"
              << std::setw(14) << "STORED"
              << "\n";
    std::cout << std::string(100, '-') << "\n";

    for (const auto& r : recipes) {
        size_t total_chunks = 0;
        for (const auto& f : r.files) {
            total_chunks += f.chunks.size();
        }
        std::cout << std::left
                  << std::setw(20) << r.model
                  << std::setw(20) << r.tag
                  << std::setw(14) << to_string(r.status)
                  << std::setw(8)  << r.files.size()
                  << std::setw(10) << total_chunks
                  << std::setw(14) << formatBytes(r.original_size_bytes)
                  << std::setw(14) << formatBytes(r.stored_size_bytes)
                  << "\n";
    }

    return 0;
}

// ── info ───────────────────────────────────────────────────

int CLI::handleInfo(const std::vector<std::string>& args, const std::string& root) {
    std::string model, tag;

    for (size_t i = 0; i < args.size(); ++i) {
        if ((args[i] == "--model" || args[i] == "-m") && i + 1 < args.size()) {
            model = args[++i];
        } else if ((args[i] == "--tag" || args[i] == "-t") && i + 1 < args.size()) {
            tag = args[++i];
        } else if (args[i] == "--help" || args[i] == "-h") {
            std::cerr
                << "Usage: checkstore info --model <model> --tag <tag>\n"
                << "\n"
                << "Options:\n"
                << "  --model, -m  Model name\n"
                << "  --tag,   -t  Tag / version name\n";
            return 0;
        }
    }

    if (model.empty() || tag.empty()) {
        std::cerr << "Error: --model and --tag are required for 'info'.\n";
        std::cerr << "Run 'checkstore info --help' for usage.\n";
        return 1;
    }

    auto meta = std::make_shared<LocalMetadataStore>(root);
    auto storage = std::make_shared<LocalStorageEngine>(root);
    auto comp = std::make_shared<IdentityCompressionEngine>();
    CheckpointManagerImpl mgr(meta, storage, comp);

    auto result = mgr.info(model, tag);
    if (!result.success) {
        std::cerr << "Error: " << result.error << std::endl;
        return 1;
    }

    // Output full Recipe as indented JSON
    std::cout << recipe_to_json_string(result.getValue(), 2) << std::endl;
    return 0;
}

} // namespace checkstore
