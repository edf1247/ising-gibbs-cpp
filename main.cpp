#include <Eigen/Core>
#include <numeric>
#include <cmath>
#include <random>
#include <iostream>

std::vector<Eigen::VectorXd> gibbs(Eigen::VectorXd initial_sample, Eigen::MatrixXd coupling_matrix, int num_warm, int num_samples) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(0.0, 1.0);


    int total_sweeps = num_warm + num_samples;
    Eigen::VectorXd current_sample = initial_sample;
    std::vector<Eigen::VectorXd> collected_samples;

    for(int sweep = 0; sweep < total_sweeps; sweep++) {
        int num_particles = current_sample.size();
        for(int particle = 0; particle < num_particles; particle++) {
            float interaction = coupling_matrix.row(particle).dot(current_sample);
            double p_particle = std::exp(2 * interaction) / (std::exp(2 * interaction) + 1);
            double u = dist(gen); // uniform random value in (0, 1)

            if (u < p_particle) {
                current_sample[particle] = 1;
            } else {
                current_sample[particle] = -1;
            }
        }
        if (sweep >= num_warm) {
            collected_samples.emplace_back(current_sample);
        }
    }
    return collected_samples;
}

int main() {

    Eigen::VectorXd initial_sample{{1.0, -1.0, -1.0, 1.0, 1.0}};
    Eigen::MatrixXd coupling_matrix{
        {0, 0.5, 0, 0.5, 0},
        {0.5, 0, 0.5, 0, 0.5},
        {0, 0.5, 0, 0.5, 0},
        {0.5, 0, 0.5, 0, 0},
        {0, 0.5, 0, 0, 0}
    };

    std::vector<Eigen::VectorXd> samples = gibbs(initial_sample, coupling_matrix, 5000, 1000);
    Eigen::VectorXd mu{{0, 0, 0, 0, 0}};
    Eigen::MatrixXd covariance;
    covariance.setZero(5, 5);

    for (const auto& sample : samples) {
        mu += sample;
    }

    mu /= samples.size();

    for (const auto& sample : samples) {
        covariance += (sample - mu) * (sample - mu).transpose();
    }
    covariance /= samples.size() - 1;

    std::cout << mu.transpose() << std::endl;
    std::cout << covariance << std::endl;
}