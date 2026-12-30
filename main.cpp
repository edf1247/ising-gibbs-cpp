#include "Types.hpp"
#include <numeric>
#include <cmath>
#include <random>
#include <iostream>

std::vector<Sample> gibbs(Sample initial_sample, std::vector<std::vector<float>> coupling_matrix, int num_warm, int num_samples, std::uniform_real_distribution<double> dist, std::mt19937 gen) {
    int total_sweeps = num_warm + num_samples;
    Sample current_sample = initial_sample;
    std::vector<Sample> collected_samples;

    for(int sweep = 0; sweep < total_sweeps; sweep++) {
        int num_particles = current_sample.spins.size();
        for(int particle = 0; particle < num_particles; particle++) {
            double interaction = std::inner_product(coupling_matrix[particle].begin(), coupling_matrix[particle].end(), current_sample.spins.begin(), 0.0);
            double p_particle = std::exp(2 * interaction) / (std::exp(2 * interaction) + 1);
            double u = dist(gen);
            if (u < p_particle) {
                current_sample.spins[particle] = 1;
            } else {
                current_sample.spins[particle] = -1;
            }
        }
        if (sweep >= num_warm) {
            collected_samples.emplace_back(current_sample);
        }
    }
    return collected_samples;
}

int main() {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    Sample initial_sample{{1, -1, -1, 1, 1}};
    std::vector<std::vector<float>> coupling_matrix
    {
        {0, 0.5, 0, 0.5, 0},
        {0.5, 0, 0.5, 0, 0.5},
        {0, 0.5, 0, 0.5, 0},
        {0.5, 0, 0.5, 0, 0},
        {0, 0.5, 0, 0, 0}
    };

    std::vector<Sample> samples = gibbs(initial_sample, coupling_matrix, 5000, 100000, dist, gen);
    Sample mu{{0, 0, 0, 0, 0}};
    for (const auto& sample : samples) {
        for(int particle = 0; particle < sample.spins.size(); particle++) {
            mu.spins[particle] += sample.spins[particle];
        }
    }
    for (int i = 0; i < mu.spins.size(); i++) {
        mu.spins[i] /= samples.size();
    }
    for(const auto& elem : mu.spins) {
        std::cout << elem  << ", ";
    }
    std::cout << std::endl;
}