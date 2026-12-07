#include <fstream>
#include <stdexcept>

template <class NeuronType, size_t PopulationSize>
class NeuralNetworkPopulationHandler
{
    public:
        NeuralNetworkPopulationHandler(NeuralNetworkArchitectureDefinition architectureDefinition, float membraneThreshold, float decayRate, float spikeStrength, float membraneThresholdSigma, float decayRateSigma, float spikeStrengthSigma)
            : architectureDefinition{architectureDefinition}, 
            numberOfNeurons{architectureDefinition.numberOfInputs + architectureDefinition.numberOfOutputs + architectureDefinition.numberInReservoir}, 
            lowestLoss{0},
            population(PopulationSize), 
            membraneThresholdMuInnerGradients(PopulationSize),
            decayRateMuInnerGradients(PopulationSize),
            spikeStrengthMuInnerGradients(PopulationSize),
            membraneThresholdSigmaInnerGradients(PopulationSize),
            decayRateSigmaInnerGradients(PopulationSize),
            spikeStrengthSigmaInnerGradients(PopulationSize),
            membraneThresholdMus(numberOfNeurons, membraneThreshold), 
            decayRateMus(numberOfNeurons, decayRate), 
            spikeStrengthMus(numberOfNeurons, spikeStrength),
            membraneThresholdSigmas(numberOfNeurons, membraneThresholdSigma),
            decayRateSigmas(numberOfNeurons, decayRateSigma),
            spikeStrengthSigmas(numberOfNeurons, spikeStrengthSigma),
            parametersFile("parameters.csv")
        {
            if (!parametersFile) {
                throw std::runtime_error("Failed to open parameters.csv.");
            }
        }

        ~NeuralNetworkPopulationHandler()
        {
            parametersFile.close();
        }
        
        void InitializePopulation()
        {
            std::random_device randomDevice;
            std::mt19937 randomEngine(randomDevice());

            for (size_t i = 0; i < PopulationSize; ++i)
            {
                std::vector<float> membraneThresholdPertubations(membraneThresholdMus.size());
                std::vector<float> decayRatePertubations(decayRateMus.size());
                std::vector<float> spikeStrengthPertubations(spikeStrengthMus.size());

                membraneThresholdMuInnerGradients[i] = std::vector<float>(membraneThresholdMus.size());
                decayRateMuInnerGradients[i] = std::vector<float>(decayRateMus.size());
                spikeStrengthMuInnerGradients[i] = std::vector<float>(spikeStrengthMus.size());

                membraneThresholdSigmaInnerGradients[i] = std::vector<float>(membraneThresholdMus.size());
                decayRateSigmaInnerGradients[i] = std::vector<float>(decayRateMus.size());
                spikeStrengthSigmaInnerGradients[i] = std::vector<float>(spikeStrengthMus.size());

                std::vector<float> populationMembraneThresholds(numberOfNeurons);
                std::vector<float> populationDecayRates(numberOfNeurons);
                std::vector<float> populationSpikeStrength(numberOfNeurons);

                for (size_t j = 0; j < membraneThresholdMus.size(); ++j)
                {
                    std::normal_distribution<float> membraneThresholdDistribution(0.0f, membraneThresholdSigmas[j]);
                    std::normal_distribution<float> decayRateDistribution(0.0f, decayRateSigmas[j]);
                    std::normal_distribution<float> spikeStrengthDistribution(0.0f, spikeStrengthSigmas[j]);

                    membraneThresholdPertubations[j] = membraneThresholdDistribution(randomEngine);
                    decayRatePertubations[j] = decayRateDistribution(randomEngine);
                    spikeStrengthPertubations[j] = spikeStrengthDistribution(randomEngine);

                    populationMembraneThresholds[j] = membraneThresholdMus[j] + membraneThresholdPertubations[j];
                    populationDecayRates[j] = decayRateMus[j] + decayRatePertubations[j];
                    populationSpikeStrength[j] = spikeStrengthMus[j] + spikeStrengthPertubations[j];

                    membraneThresholdMuInnerGradients[i][j] = muInnerGradient(membraneThresholdSigmas[j], membraneThresholdPertubations[j]);
                    decayRateMuInnerGradients[i][j] = muInnerGradient(decayRateSigmas[j], decayRatePertubations[j]);
                    spikeStrengthMuInnerGradients[i][j] = muInnerGradient(spikeStrengthSigmas[j], spikeStrengthPertubations[j]);

                    membraneThresholdSigmaInnerGradients[i][j] = sigmaInnerGradient(membraneThresholdSigmas[j], membraneThresholdPertubations[j]);
                    decayRateSigmaInnerGradients[i][j] = sigmaInnerGradient(decayRateSigmas[j], decayRatePertubations[j]);
                    spikeStrengthSigmaInnerGradients[i][j] = sigmaInnerGradient(spikeStrengthSigmas[j], spikeStrengthPertubations[j]);
                }



                population[i] = NeuralNetworkTestExecutor<NeuronType>{architectureDefinition, populationMembraneThresholds, populationDecayRates, populationSpikeStrength};
                population[i].SetUpNetwork();
            }
        }

        void ExecutePopulation(auto& optimizer)
        {
            std::vector<float> membraneMuGradient(membraneThresholdMus.size(), 0.0f);
            std::vector<float> membraneSigmaGradient(membraneThresholdSigmas.size(), 0.0f);
            std::vector<float> decayRateMuGradient(decayRateMus.size(), 0.0f);
            std::vector<float> decayRateSigmaGradient(decayRateSigmas.size(), 0.0f);
            std::vector<float> spikeStrengthMuGradient(spikeStrengthMus.size(), 0.0f);
            std::vector<float> spikeStrengthSigmaGradient(spikeStrengthSigmas.size(), 0.0f);

            float totalPopulationLoss = 0.0f;

            for (size_t i = 0; i < PopulationSize; ++i)
            {
                auto populationLoss = population[i].Execute();
                auto membraneRegularizationLoss = population[i].GetMembraneThresholdRegularizationLoss();
                auto objective = populationLoss + 0.0f*membraneRegularizationLoss;
                totalPopulationLoss += objective;

                for(size_t j = 0; j < membraneThresholdMus.size(); ++j)
                {
                    membraneMuGradient[j] += objective*membraneThresholdMuInnerGradients[i][j];
                    membraneSigmaGradient[j] += objective*membraneThresholdSigmaInnerGradients[i][j];
                    decayRateMuGradient[j] += objective*decayRateMuInnerGradients[i][j];
                    decayRateSigmaGradient[j] += objective*decayRateSigmaInnerGradients[i][j];
                    spikeStrengthMuGradient[j] += objective*spikeStrengthMuInnerGradients[i][j];
                    spikeStrengthSigmaGradient[j] += objective*spikeStrengthSigmaInnerGradients[i][j];
                }
            }

            totalPopulationLoss /= static_cast<float>(PopulationSize);
            long discreteLoss = static_cast<long>(totalPopulationLoss); // Convert to int
            // if(discreteLoss < lowestLoss) lowestLoss = discreteLoss;
            // std::cout << std::string(discreteLoss + lowestLoss, ' ') << "* " << totalPopulationLoss << std::endl;

            WriteParametersToFile(totalPopulationLoss);

            /* Each coordinate estimates its own expectation; do not average across coordinates. */
            for(size_t j = 0; j < membraneThresholdMus.size(); ++j)
            {
                membraneMuGradient[j] /= static_cast<float>(PopulationSize);
                membraneSigmaGradient[j] /= static_cast<float>(PopulationSize);
                decayRateMuGradient[j] /= static_cast<float>(PopulationSize);
                decayRateSigmaGradient[j] /= static_cast<float>(PopulationSize);
                spikeStrengthMuGradient[j] /= static_cast<float>(PopulationSize);
                spikeStrengthSigmaGradient[j] /= static_cast<float>(PopulationSize);
            }

            optimizer.ApplyGradients(
                membraneThresholdMus, membraneThresholdSigmas, membraneMuGradient, membraneSigmaGradient,
                decayRateMus, decayRateSigmas, decayRateMuGradient, decayRateSigmaGradient,
                spikeStrengthMus, spikeStrengthSigmas, spikeStrengthMuGradient, spikeStrengthSigmaGradient);
        }

        void PrintAverageNetwork() const 
        {
            std::cout << "Membrane thresholds: {";
            for(size_t i{0}; i < membraneThresholdMus.size() - 1; ++i)
            {
                std::cout << membraneThresholdMus[i] << ", ";
            }
            std::cout << membraneThresholdMus.back() << "}\n";

            std::cout << "Decay rates: {";
            for(size_t i{0}; i < decayRateMus.size() - 1; ++i)
            {
                std::cout << decayRateMus[i] << ", ";
            }
            std::cout << decayRateMus.back() << "}\n";

            std::cout << "Spike strengths: {";
            for(size_t i{0}; i < spikeStrengthMus.size() - 1; ++i)
            {
                std::cout << spikeStrengthMus[i] << ", ";
            }
            std::cout << spikeStrengthMus.back() << "}\n";
        }

        std::tuple<std::vector<float>, std::vector<float>, std::vector<float>> GetAverageParameters() const
        {
            return {membraneThresholdMus, decayRateMus, spikeStrengthMus};
        }

    private:
        int numberOfNeurons;
        int lowestLoss;
        NeuralNetworkArchitectureDefinition architectureDefinition;
        std::vector<NeuralNetworkTestExecutor<NeuronType>> population;

        std::vector<std::vector<float>> membraneThresholdMuInnerGradients;
        std::vector<std::vector<float>> decayRateMuInnerGradients;
        std::vector<std::vector<float>> spikeStrengthMuInnerGradients;

        std::vector<std::vector<float>> membraneThresholdSigmaInnerGradients;
        std::vector<std::vector<float>> decayRateSigmaInnerGradients;
        std::vector<std::vector<float>> spikeStrengthSigmaInnerGradients;

        std::vector<float> membraneThresholdMus;
        std::vector<float> decayRateMus;
        std::vector<float> spikeStrengthMus;

        std::vector<float> membraneThresholdSigmas;
        std::vector<float> decayRateSigmas;
        std::vector<float> spikeStrengthSigmas;
        std::ofstream parametersFile;

        std::function<float(float, float)> muInnerGradient = [](float sigma, float epsilon) {
            return epsilon/sigma/sigma;
        };
        std::function<float(float, float)> sigmaInnerGradient = [](float sigma, float epsilon) {
            return (epsilon*epsilon - sigma*sigma)/(sigma*sigma*sigma);
        };

        void WriteParametersToFile(float totalPopulationLoss)
        {
            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                parametersFile << membraneThresholdMus[j] << ';';
            }
            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                parametersFile << membraneThresholdSigmas[j] << ';';
            }
            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                parametersFile << decayRateMus[j] << ';';
            }
            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                parametersFile << decayRateSigmas[j] << ';';
            }
            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                parametersFile << spikeStrengthMus[j] << ';';
            }
            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                parametersFile << spikeStrengthSigmas[j] << ';';
            }
            parametersFile << totalPopulationLoss << '\n';
            if (!parametersFile) {
                throw std::runtime_error("Failed to write to parameters.csv.");
            }
        }
};