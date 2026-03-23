#include "core/Common.h"
#include <cassert>
#include <iostream>
#include <string>

using namespace checkstore;

void test_result_ok() {
    auto r = Result<int>::Ok(42);
    assert(r.success);
    assert(r.error.empty());
    assert(r.getValue() == 42);
    std::cout << "  PASS: Result::Ok(int)" << std::endl;
}

void test_result_ok_string() {
    auto r = Result<std::string>::Ok("hello");
    assert(r.success);
    assert(r.getValue() == "hello");
    std::cout << "  PASS: Result::Ok(string)" << std::endl;
}

void test_result_err() {
    auto r = Result<int>::Err("something went wrong");
    assert(!r.success);
    assert(r.error == "something went wrong");
    assert(!r.value.has_value());
    std::cout << "  PASS: Result::Err()" << std::endl;
}

void test_result_err_throws_on_get() {
    auto r = Result<int>::Err("bad");
    bool threw = false;
    try {
        r.getValue();
    } catch (const std::runtime_error& e) {
        threw = true;
        std::string msg = e.what();
        assert(msg.find("bad") != std::string::npos);
    }
    assert(threw);
    std::cout << "  PASS: Result::Err throws on getValue()" << std::endl;
}

void test_status_to_string() {
    assert(to_string(CheckpointStatus::UPLOADING) == "UPLOADING");
    assert(to_string(CheckpointStatus::AVAILABLE) == "AVAILABLE");
    assert(to_string(CheckpointStatus::RESTORING) == "RESTORING");
    assert(to_string(CheckpointStatus::FAILED) == "FAILED");
    std::cout << "  PASS: to_string(CheckpointStatus)" << std::endl;
}

void test_status_from_string() {
    assert(checkpoint_status_from_string("UPLOADING") == CheckpointStatus::UPLOADING);
    assert(checkpoint_status_from_string("AVAILABLE") == CheckpointStatus::AVAILABLE);
    assert(checkpoint_status_from_string("RESTORING") == CheckpointStatus::RESTORING);
    assert(checkpoint_status_from_string("FAILED") == CheckpointStatus::FAILED);
    std::cout << "  PASS: checkpoint_status_from_string()" << std::endl;
}

void test_status_from_string_invalid() {
    bool threw = false;
    try {
        checkpoint_status_from_string("INVALID");
    } catch (const std::invalid_argument& e) {
        threw = true;
        std::string msg = e.what();
        assert(msg.find("INVALID") != std::string::npos);
    }
    assert(threw);
    std::cout << "  PASS: checkpoint_status_from_string(invalid) throws" << std::endl;
}

void test_status_roundtrip() {
    for (auto s : {CheckpointStatus::UPLOADING, CheckpointStatus::AVAILABLE,
                   CheckpointStatus::RESTORING, CheckpointStatus::FAILED}) {
        assert(checkpoint_status_from_string(to_string(s)) == s);
    }
    std::cout << "  PASS: CheckpointStatus roundtrip" << std::endl;
}

int main() {
    std::cout << "=== test_common ===" << std::endl;

    test_result_ok();
    test_result_ok_string();
    test_result_err();
    test_result_err_throws_on_get();
    test_status_to_string();
    test_status_from_string();
    test_status_from_string_invalid();
    test_status_roundtrip();

    std::cout << "=== ALL PASSED ===" << std::endl;
    return 0;
}
