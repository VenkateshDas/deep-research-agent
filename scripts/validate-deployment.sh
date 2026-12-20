#!/bin/bash

# ================================
# Docker Deployment Validation Script
# ================================
# Purpose: Validate optimizations and check deployment health
# ================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Counters
PASSED=0
FAILED=0
WARNINGS=0

# Function to print colored output
print_header() {
    echo ""
    echo -e "${CYAN}================================${NC}"
    echo -e "${CYAN}$1${NC}"
    echo -e "${CYAN}================================${NC}"
}

print_test() {
    echo -e "${BLUE}[TEST]${NC} $1"
}

print_pass() {
    echo -e "${GREEN}[PASS]${NC} $1"
    ((PASSED++))
}

print_fail() {
    echo -e "${RED}[FAIL]${NC} $1"
    ((FAILED++))
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
    ((WARNINGS++))
}

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

# Check if container exists and is running
check_container() {
    local container=$1
    local optional=${2:-false}

    if docker ps --format '{{.Names}}' | grep -q "^${container}$"; then
        print_pass "Container '$container' is running"
        return 0
    elif $optional; then
        print_warning "Optional container '$container' is not running (this is OK)"
        return 0
    else
        print_fail "Container '$container' is not running"
        return 1
    fi
}

# Check container resource usage
check_resource_usage() {
    local container=$1
    local max_cpu=$2
    local max_mem=$3

    if ! docker ps --format '{{.Names}}' | grep -q "^${container}$"; then
        return 0  # Skip if container not running
    fi

    local stats=$(docker stats --no-stream --format "{{.CPUPerc}},{{.MemPerc}}" $container)
    local cpu=$(echo $stats | cut -d',' -f1 | sed 's/%//')
    local mem=$(echo $stats | cut -d',' -f2 | sed 's/%//')

    # Remove potential decimal points for comparison
    cpu_int=$(echo $cpu | cut -d'.' -f1)
    mem_int=$(echo $mem | cut -d'.' -f1)

    # Check CPU
    if [ -n "$cpu_int" ] && [ "$cpu_int" -lt "$max_cpu" ]; then
        print_pass "Container '$container' CPU usage: ${cpu}% (< ${max_cpu}%)"
    else
        print_warning "Container '$container' CPU usage: ${cpu}% (target: < ${max_cpu}%)"
    fi

    # Check Memory
    if [ -n "$mem_int" ] && [ "$mem_int" -lt "$max_mem" ]; then
        print_pass "Container '$container' memory usage: ${mem}% (< ${max_mem}%)"
    else
        print_warning "Container '$container' memory usage: ${mem}% (target: < ${max_mem}%)"
    fi
}

# Check container health
check_health() {
    local container=$1

    if ! docker ps --format '{{.Names}}' | grep -q "^${container}$"; then
        return 0  # Skip if container not running
    fi

    local health=$(docker inspect --format='{{.State.Health.Status}}' $container 2>/dev/null || echo "none")

    if [ "$health" = "healthy" ]; then
        print_pass "Container '$container' health check: $health"
    elif [ "$health" = "none" ]; then
        print_info "Container '$container' has no health check configured"
    else
        print_warning "Container '$container' health check: $health"
    fi
}

# Check endpoint
check_endpoint() {
    local url=$1
    local name=$2
    local expected_status=${3:-200}

    local status=$(curl -s -o /dev/null -w "%{http_code}" $url 2>/dev/null || echo "000")

    if [ "$status" = "$expected_status" ]; then
        print_pass "Endpoint '$name' ($url) returned $status"
    else
        print_fail "Endpoint '$name' ($url) returned $status (expected $expected_status)"
    fi
}

# Check image size
check_image_size() {
    local image=$1
    local max_size_mb=$2

    if ! docker images --format '{{.Repository}}:{{.Tag}}' | grep -q "$image"; then
        print_warning "Image '$image' not found"
        return
    fi

    local size_str=$(docker images --format '{{.Size}}' $image)

    # Convert size to MB (handle GB as well)
    if [[ $size_str == *"GB"* ]]; then
        local size_gb=$(echo $size_str | sed 's/GB//')
        local size_mb=$(echo "$size_gb * 1024" | bc)
    else
        local size_mb=$(echo $size_str | sed 's/MB//')
    fi

    # Remove decimal for integer comparison
    size_mb_int=$(echo $size_mb | cut -d'.' -f1)

    if [ "$size_mb_int" -lt "$max_size_mb" ]; then
        print_pass "Image '$image' size: ${size_str} (< ${max_size_mb} MB)"
    else
        print_warning "Image '$image' size: ${size_str} (target: < ${max_size_mb} MB)"
    fi
}

# Main validation function
main() {
    print_header "Docker Deployment Validation"

    # Check which compose file is being used
    if docker ps --format '{{.Names}}' | grep -q "chainlit"; then
        print_info "Docker containers detected, proceeding with validation..."
    else
        print_fail "No containers running. Start deployment first:"
        echo "  Production: docker-compose -f docker-compose.prod.yml up -d"
        echo "  Development: docker-compose up -d"
        exit 1
    fi

    # 1. Container Status Checks
    print_header "1. Container Status"
    check_container "chainlit"
    check_container "pgvector"
    check_container "searxng"
    check_container "redis"
    check_container "phoenix" true  # Optional

    # 2. Resource Usage Checks
    print_header "2. Resource Usage"
    print_info "Checking resource usage (this may take a few seconds)..."
    sleep 2  # Let stats stabilize

    check_resource_usage "chainlit" 30 90
    check_resource_usage "pgvector" 10 40
    check_resource_usage "searxng" 5 90
    check_resource_usage "redis" 5 30
    check_resource_usage "phoenix" 5 95

    # 3. Health Checks
    print_header "3. Health Checks"
    check_health "chainlit"
    check_health "pgvector"
    check_health "searxng"
    check_health "redis"
    check_health "phoenix"

    # 4. Endpoint Checks
    print_header "4. Endpoint Availability"
    check_endpoint "http://localhost:8000/health" "Chainlit Health" 200
    check_endpoint "http://localhost:8080/" "SearXNG" 200
    check_endpoint "http://localhost:6006/" "Phoenix UI" 200

    # 5. Image Size Checks
    print_header "5. Image Sizes"
    check_image_size "agent-exp-chainlit:latest" 1300
    check_image_size "pgvector/pgvector:pg16" 500
    check_image_size "searxng/searxng:latest" 250
    check_image_size "redis:alpine" 100

    # 6. Docker System Health
    print_header "6. Docker System Health"

    # Check total resource usage
    print_info "Overall Docker resource usage:"
    docker system df

    # 7. Configuration Validation
    print_header "7. Configuration Validation"

    # Check if Alpine image is being used
    if docker inspect chainlit 2>/dev/null | grep -q "alpine"; then
        print_pass "Chainlit is using Alpine-based image"
    else
        print_info "Chainlit is using Debian-based image (consider switching to Alpine)"
    fi

    # Check if watch mode is disabled (production check)
    if docker inspect chainlit 2>/dev/null | grep "Cmd" | grep -q -- "-w"; then
        print_warning "Watch mode (-w) is enabled (high CPU usage expected in dev mode)"
    else
        print_pass "Watch mode (-w) is disabled (production configuration)"
    fi

    # 8. Summary
    print_header "Validation Summary"
    echo ""
    echo -e "  ${GREEN}Passed:${NC}   $PASSED"
    echo -e "  ${YELLOW}Warnings:${NC} $WARNINGS"
    echo -e "  ${RED}Failed:${NC}   $FAILED"
    echo ""

    if [ $FAILED -eq 0 ]; then
        if [ $WARNINGS -eq 0 ]; then
            print_pass "All validation checks passed! Deployment is optimal."
            exit 0
        else
            print_warning "Validation completed with warnings. Review above for details."
            exit 0
        fi
    else
        print_fail "Validation failed. Please review errors above."
        exit 1
    fi
}

# Run main function
main
