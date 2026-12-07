template<size_t numberOfNeurons>
class RMSPropOptimizer
{
    public:
        RMSPropOptimizer() : RMSPropOptimizer(0.01f, 0.01f, 0.9f) {}
        RMSPropOptimizer(float muLearningRate = 0.01f, float sigmaLearningRate = 0.01f, float decay = 0.9f) : 
            muLearningRate{muLearningRate},
            sigmaLearningRate{sigmaLearningRate},
            decay{decay},
            membraneThresholdMuSpeedAverage(numberOfNeurons, 0.0f),
            membraneThresholdSigmasSpeedAverage(numberOfNeurons, 0.0f),
            decayRateMusSpeedAverage(numberOfNeurons, 0.0f),
            decayRateSigmasSpeedAverage(numberOfNeurons, 0.0f),
            spikeStrengthMusSpeedAverage(numberOfNeurons, 0.0f),
            spikeStrengthSigmasSpeedAverage(numberOfNeurons, 0.0f)
            {}
        void ApplyGradients(
                std::vector<float>& membraneThresholdMus, 
                std::vector<float>& membraneThresholdSigmas, 
                const std::vector<float>& membraneMuGradient, 
                const std::vector<float>& membraneSigmaGradient,
                std::vector<float>& decatRateMus, 
                std::vector<float>& decayRateSigmas, 
                const std::vector<float>& decayRateMuGradient, 
                const std::vector<float>& decayRateSigmaGradient,
                std::vector<float>& spikeStrengthMus, 
                std::vector<float>& spikeStrengthSigmas, 
                const std::vector<float>& spikeStrengthMuGradient, 
                const std::vector<float>& spikeStrengthSigmaGradient)
        {
            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                membraneThresholdMuSpeedAverage[j] = updateMovingAverage(membraneMuGradient[j], membraneThresholdMuSpeedAverage[j]);
                membraneThresholdSigmasSpeedAverage[j] = updateMovingAverage(membraneSigmaGradient[j], membraneThresholdSigmasSpeedAverage[j]);
                decayRateMusSpeedAverage[j] = updateMovingAverage(decayRateMuGradient[j], decayRateMusSpeedAverage[j]);
                decayRateSigmasSpeedAverage[j] = updateMovingAverage(decayRateSigmaGradient[j], decayRateSigmasSpeedAverage[j]);
                spikeStrengthMusSpeedAverage[j] = updateMovingAverage(spikeStrengthMuGradient[j], spikeStrengthMusSpeedAverage[j]);
                spikeStrengthSigmasSpeedAverage[j] = updateMovingAverage(spikeStrengthSigmaGradient[j], spikeStrengthSigmasSpeedAverage[j]);
            }

            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                membraneThresholdMus[j] -= getMuGradientStep(membraneMuGradient[j], membraneThresholdMuSpeedAverage[j]);
                membraneThresholdSigmas[j] -= getSigmaGradientStep(membraneSigmaGradient[j], membraneThresholdSigmasSpeedAverage[j]);
                decatRateMus[j] -= getMuGradientStep(decayRateMuGradient[j], decayRateMusSpeedAverage[j]);
                decayRateSigmas[j] -= getSigmaGradientStep(decayRateSigmaGradient[j], decayRateSigmasSpeedAverage[j]);
                spikeStrengthMus[j] -= getMuGradientStep(spikeStrengthMuGradient[j], spikeStrengthMusSpeedAverage[j]);
                spikeStrengthSigmas[j] -= getSigmaGradientStep(spikeStrengthSigmaGradient[j], spikeStrengthSigmasSpeedAverage[j]);
            }

            for(size_t j = 0; j < numberOfNeurons; ++j)
            {
                /* Ensure membrane potentials remain positive */
                // if(membraneThresholdMus[j] < 0.000001f) membraneThresholdMus[j] = 0.000001f;

                /* Ensure sigmas remain positive */
                if(membraneThresholdSigmas[j] < 0.000001f) membraneThresholdSigmas[j] = 0.000001f;
                if(decayRateSigmas[j] < 0.000001f) decayRateSigmas[j] = 0.000001f;
                if(spikeStrengthSigmas[j] < 0.000001f) spikeStrengthSigmas[j] = 0.000001f;
            }
        }
    
    private:
        float muLearningRate;
        float sigmaLearningRate;
        float decay;
        std::vector<float> membraneThresholdMuSpeedAverage;
        std::vector<float> membraneThresholdSigmasSpeedAverage;
        std::vector<float> decayRateMusSpeedAverage;
        std::vector<float> decayRateSigmasSpeedAverage;
        std::vector<float> spikeStrengthMusSpeedAverage;
        std::vector<float> spikeStrengthSigmasSpeedAverage;
        std::function<float(float, float)> updateMovingAverage = [this](float grad, float oldAvg) { return this->decay*oldAvg + grad*grad*(1.0f-this->decay); };
        std::function<float(float, float)> getMuGradientStep = [this](float grad, float avg) { return this->muLearningRate*grad/(sqrtf(avg) + 0.00001f); };
        std::function<float(float, float)> getSigmaGradientStep = [this](float grad, float avg) { return this->sigmaLearningRate*grad/(sqrtf(avg) + 0.00001f); };
};