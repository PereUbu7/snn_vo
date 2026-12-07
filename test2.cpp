#include <iostream>
#include <memory>
#include <array>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>
#include <tuple>

#include "Time.hpp"
#include "LazyNeuron.hpp"
#include "NeuralNetwork.hpp"
#include "Data.hpp"
#include "NeuralNetworkTestExecutor.hpp"
#include "NeuralNetworkPopulationHandler.hpp"
#include "GradientDescentOptimizer.hpp"
#include "RMSPropOptimizer.hpp"

int main() {
    std::cout << "Starting up..." << std::endl;
    
    RMSPropOptimizer<13> optimizer(0.0005f, 0.005f, 0.08f);
    // GradientDescentOptimizer<13> optimizer(0.0005f);

    NeuralNetworkArchitectureDefinition arcDef 
    {
        .numberOfInputs = 2, 
        .numberOfOutputs = 2,
        .numberInReservoir = 9,
        .inputNeuronConnections = {{0}, {2}},
        .reservoirNeuronConnections = {{1, 4}, {4}, {1, 4}, {6, 7}, {3, 5}, {7, 8}, {}, {}, {}},
        .outputNeuronConnections = {{6, 7}, {7, 8}}
    };

    NeuralNetworkPopulationHandler<LazyNeuron, 200> populationHandler(arcDef, 1.0f, 0.01f, 1.0f, 1.1f, 1.1f, 1.1f);
    
    const auto tickStart = std::chrono::high_resolution_clock::now();
    
    for (int generation = 0; generation < 3000; ++generation) {
        populationHandler.InitializePopulation();
        populationHandler.ExecutePopulation(optimizer);
    }
    
    populationHandler.InitializePopulation();
    populationHandler.ExecutePopulation(optimizer);

    const auto tickEnd = std::chrono::high_resolution_clock::now();
    const auto tickDuration = std::chrono::duration_cast<std::chrono::microseconds>(tickEnd - tickStart);
    std::cout << "Time: " << tickDuration.count() << " microseconds" << std::endl;

    populationHandler.PrintAverageNetwork();

    /* Test run found network */
    std::cout << "------------ Test run of mean network ------------\n";
    auto [membraneThresholds, decayRates, spikeStrengths] = populationHandler.GetAverageParameters();

    NeuralNetworkTestExecutor<IterativeNeuron> testExecutor(arcDef, membraneThresholds, decayRates, spikeStrengths);
    testExecutor.SetUpNetwork(true);
    testExecutor.Execute(true);

    return 0;
}