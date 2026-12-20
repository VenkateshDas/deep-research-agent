#!/bin/bash

# ================================
# Docker Cleanup and Optimization Script
# ================================
# Purpose: Clean up Docker resources to save disk space
# Expected savings: ~24.8 GB (21 GB cache + 3.8 GB images)
# ================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to show disk usage before cleanup
show_disk_usage_before() {
    print_info "Docker disk usage BEFORE cleanup:"
    docker system df
    echo ""
}

# Function to show disk usage after cleanup
show_disk_usage_after() {
    print_info "Docker disk usage AFTER cleanup:"
    docker system df
    echo ""
}

# Function to calculate space saved
calculate_savings() {
    local before=$1
    local after=$2
    local saved=$((before - after))
    local saved_gb=$(echo "scale=2; $saved / 1024 / 1024 / 1024" | bc)
    print_success "Space saved: ${saved_gb} GB"
}

# Main cleanup function
main() {
    print_info "Starting Docker cleanup..."
    echo ""

    # Show current usage
    show_disk_usage_before

    # Get initial disk usage
    BEFORE=$(df / | tail -1 | awk '{print $3}')

    # Ask for confirmation
    read -p "$(echo -e ${YELLOW}Do you want to proceed with cleanup? [y/N]:${NC} )" -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        print_warning "Cleanup cancelled by user"
        exit 0
    fi

    # 1. Stop all running containers (optional)
    read -p "$(echo -e ${YELLOW}Stop all running containers? [y/N]:${NC} )" -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Stopping all running containers..."
        docker stop $(docker ps -q) 2>/dev/null || print_warning "No running containers to stop"
        print_success "Containers stopped"
    fi

    # 2. Remove stopped containers
    print_info "Removing stopped containers..."
    docker container prune -f
    print_success "Stopped containers removed"
    echo ""

    # 3. Remove dangling images
    print_info "Removing dangling images..."
    docker image prune -f
    print_success "Dangling images removed"
    echo ""

    # 4. Remove unused images (aggressive)
    read -p "$(echo -e ${YELLOW}Remove ALL unused images (including untagged)? [y/N]:${NC} )" -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Removing all unused images..."
        docker image prune -a -f
        print_success "All unused images removed (expected: ~3.8 GB)"
    fi
    echo ""

    # 5. Remove build cache (most space savings)
    read -p "$(echo -e ${YELLOW}Remove build cache? [y/N]:${NC} )" -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Removing build cache..."
        docker builder prune -a -f
        print_success "Build cache removed (expected: ~21 GB)"
    fi
    echo ""

    # 6. Remove unused volumes
    print_info "Removing dangling volumes..."
    docker volume prune -f
    print_success "Dangling volumes removed (expected: ~346 kB)"
    echo ""

    # 7. Remove unused networks
    print_info "Removing unused networks..."
    docker network prune -f
    print_success "Unused networks removed"
    echo ""

    # 8. System-wide cleanup (everything unused)
    read -p "$(echo -e ${YELLOW}Perform system-wide cleanup (all unused resources)? [y/N]:${NC} )" -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Performing system-wide cleanup..."
        docker system prune -a -f --volumes
        print_success "System-wide cleanup complete"
    fi
    echo ""

    # Show final usage
    show_disk_usage_after

    # Get final disk usage and calculate savings
    AFTER=$(df / | tail -1 | awk '{print $3}')
    calculate_savings $BEFORE $AFTER

    print_success "Docker cleanup completed successfully!"
    echo ""
    print_info "Next steps:"
    echo "  1. Rebuild optimized images: docker-compose -f docker-compose.prod.yml build"
    echo "  2. Start production services: docker-compose -f docker-compose.prod.yml up -d"
    echo "  3. Check logs: docker-compose -f docker-compose.prod.yml logs -f chainlit"
}

# Run main function
main
