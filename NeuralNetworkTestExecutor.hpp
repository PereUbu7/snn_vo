template<class NeuronType>
class NeuralNetworkTestExecutor
{
    public:
        NeuralNetworkTestExecutor() {}
        NeuralNetworkTestExecutor(NeuralNetworkArchitectureDefinition networkDefinition, const std::vector<float>& membraneThresholds, const std::vector<float>& decayRates, const std::vector<float>& spikeStrengths)
            : network{}, 
            networkDefinition{networkDefinition}, 
            membraneThresholds(membraneThresholds), 
            decayRates(decayRates), 
            spikeStrengths(spikeStrengths) {}
        void SetUpNetwork(bool verbose = false)
        {
            network = NeuralNetwork<NeuronType>(networkDefinition, membraneThresholds, decayRates, spikeStrengths);
            network.SetUpConnections(verbose);
        }

        float Execute(bool verbose = false)
        {
            auto inputNeuron1 = network.GetInputNeuron(0);
            auto inputNeuron2 = network.GetInputNeuron(1);

            auto outputNeuron1 = network.GetOutputNeuron(0);
            auto outputNeuron2 = network.GetOutputNeuron(1);

            Data data{};
            auto sampledData = data.SampleData();

            float totalLoss = 0.0f;

            for (const auto& datapoint : sampledData)
            {
                network.Reset();
                if(verbose) std::cout << "Executing datapoint\n";
                
                int neuron1SpikeCount{0};
                int neuron2SpikeCount{0};

                for (const auto& timeStep : datapoint)
                {
                    const auto& inputNeurons = std::get<0>(timeStep);
                    if(inputNeurons[0] > 0.5f)
                    {
                        inputNeuron1->ReceiveSpike(1.0f);
                    }
                    if(inputNeurons[1] > 0.5f)
                    {
                        inputNeuron2->ReceiveSpike(1.0f);
                    }

                    if(verbose) std::cout << "Tick\n";

                    network.Tick(0.01f);

                    neuron1SpikeCount += network.GetOutputNeuron(0)->HasSpiked() ? 1 : 0;
                    neuron2SpikeCount += network.GetOutputNeuron(1)->HasSpiked() ? 1 : 0;

                    auto neuron1Spiked = network.GetOutputNeuron(0)->HasSpiked() ? 1.0f : 0.0f;
                    auto neuron2Spiked = network.GetOutputNeuron(1)->HasSpiked() ? 1.0f : 0.0f;

                    auto loss1Value = crossEntropyLoss(neuron1Spiked, std::get<1>(timeStep)[0]);
                    auto loss2Value = crossEntropyLoss(neuron2Spiked, std::get<1>(timeStep)[1]);

                    totalLoss += loss1Value + loss2Value;
                }

                // bool predictedClass1 = neuron1SpikeCount > neuron2SpikeCount;
                // bool predictedClass2 = neuron2SpikeCount > neuron1SpikeCount;

                // totalLoss += predictedClass1 && std::get<1>(datapoint[0])[0] > 0.5f ||
                // predictedClass2 && std::get<1>(datapoint[0])[1] > 0.5f ? 0.0f : (neuron1SpikeCount-neuron2SpikeCount)*(neuron1SpikeCount-neuron2SpikeCount);

                // totalLoss += crossEntropyLoss(neuron1SpikeCount > neuron2SpikeCount ? 1.0f : 0.0f, std::get<1>(datapoint[0])[0]);
                // totalLoss += crossEntropyLoss(neuron2SpikeCount > neuron1SpikeCount ? 1.0f : 0.0f, std::get<1>(datapoint[0])[1]);
            }

            return totalLoss;
        }

        float GetMembraneThresholdRegularizationLoss() const
        {
            float loss{0.0f};
            for(float threshold : membraneThresholds)
            {
                /* Stay close to 1.0f */
                loss += std::abs(threshold - 1.0f);

                /* Stay positive */
                loss += threshold < 0.0f ? std::abs(threshold) + threshold*threshold : 0.0f;
            }

            for(float decayRate : decayRates)
            {
                /* Stays close to zero */
                loss += std::abs(decayRate);
            }

            return loss/membraneThresholds.size();
        }



    private:
        /* Architecture hyperparameters */
        NeuralNetwork<NeuronType> network;
        NeuralNetworkArchitectureDefinition networkDefinition;

        /* Neuron parameters */
        std::vector<float> membraneThresholds;
        std::vector<float> decayRates;
        std::vector<float> spikeStrengths;

        std::function<float(float, float)> crossEntropyLoss = [](float predicted, float target) {
                        return - (target * std::log(predicted + 1e-9f) + (1.0f - target) * std::log(1.0f - predicted + 1e-9f));
                    };
};