#include <cstddef>
#include <string>
#include <fstream>
#include <andres/graph/hdf5/hdf5.hxx>
#include "andres/graph/graph.hxx"
#include "andres/graph/multicut/greedy-additive.hxx"
#include "andres/graph/multicut/kernighan-lin.hxx"
#include <tclap/CmdLine.h>
#include "Timer.hpp"
#include "utils.hxx"
#include <limits>
//#include "andres/ilp/cplex.hxx"


using namespace andres::graph;

typedef double value_type;
typedef std::size_t size_type;

struct Parameters {
  std::vector<value_type> theta_ { -0.5, 2.0 };
  std::string inputFileName_;
  std::string outFileName_;  
  value_type bias_ { .5 };
};

inline void
parseCommandLine(
    int argc, 
    char** argv, 
    Parameters& parameters
) {
    try {
        TCLAP::CmdLine tclap("mc higher order", ' ', "1.0");
        TCLAP::ValueArg<std::string> argInputFileName("i", "input", ".txt", true, parameters.inputFileName_, "INPUT", tclap);
        TCLAP::ValueArg<std::string> argOutFileName("o", "hdf5-file", "hdf5 file (output)", true, parameters.outFileName_, "OUTPUT_HDF5_FILE", tclap);
        TCLAP::MultiArg<value_type> argTheta("t", "theta", "Coefficients of a polynomial (starting with the constant term). Use multiple, e.g. -t -0.5 -t 2.0", false, "THETA-i", tclap);
        TCLAP::ValueArg<value_type> argBias("b", "bias", "logistic prior probability for pixels to be cut", false, parameters.bias_, "BIAS", tclap);
        
        tclap.parse(argc, argv);

        parameters.inputFileName_ = argInputFileName.getValue();
        parameters.outFileName_ = argOutFileName.getValue();
        
        if(argTheta.isSet())
            parameters.theta_ = argTheta.getValue();
        if(parameters.theta_.size() == 0)
            std::cerr<<"internal error."<<std::endl;
        parameters.bias_ = argBias.getValue();
    }
    catch(TCLAP::ArgException& e) {
      std::cerr<<e.error()<<std::endl;
    }
}

void loadProblem(const Parameters& parameters, andres::graph::Graph<>& graph,std::vector<double>& weights){

  std::string aFilename = parameters.inputFileName_;
  std::ifstream aIn(aFilename.c_str());
  if (!aIn.is_open()) return;
  int noNodes;
  aIn>>noNodes;
  int aSize;
  aIn >> aSize;
  
  
  std::cout<<noNodes<<" "<<aSize<<std::endl;
  graph.assign(noNodes);
  for (int i = 0; i < aSize; ++i) {
    std::size_t dummy;
    aIn >> dummy;
    std::size_t v1 = dummy;
    aIn >> dummy;
    std::size_t v2 = dummy;
    float fdummy;
     
    aIn >> fdummy;
    float dist = fdummy;
    graph.insertEdge(v1,v2);
    

    float weight;
    
    float bp=parameters.bias_;
    float b= ::log(std::max(0.001f,bp)/std::max(0.001f,(1-bp))); //KK
    //if the cost in your input file is real valued (positive and negative floats, negative edges are repultive):
    //weight=dist;
    //dist=(dist+1)/2.f; //KK
    //if the cost in the input file are probabilities:
    // the weight is defined as the log (max(0.001, dist)/max(0.001, 1-dist)) + bias term
    weight =::log(std::max(0.001f,(dist))/std::max(0.001f,(1-(dist))))+b; //KK
    //weight =dist;
    //if (i < 10)
    //  std::cout<<v1<<" "<<v2<<" "<<dist<<" "<<weight<<std::endl;
    
    //if the cost in the input file are distances, specify with parameters theta the paramters of the logistic function that turns them into probabilities and use:
    //weight = 1.f/(1.f+exp(parameters.theta_[0]+parameters.theta_[1]*(dist)));
    //weight =::log(std::max(0.001f,(weight))/std::max(0.001f,(1-(weight))))+b;
    weights.push_back(static_cast<double>(weight));
  }
}
 


void solveProblem(const Parameters& parameters,andres::graph::Graph<>& graph,std::vector<double>& weights){
  //std::vector<float> weights(graph.numberOfEdges(),0.00);
  std::cout<<"Number of Edges at beginning: "<<graph.numberOfEdges()<<" "<<std::endl;
  
  std::vector<char> edge_labels(graph.numberOfEdges(), 0); // alle nodes sind in cluster 0
  Timer t;
  t.start();
  andres::graph::multicut::greedyAdditiveEdgeContraction(graph, weights, edge_labels);  // pre-clustering, kann schon ziemlich gut sein
  //andres::graph::multicut::kernighanLin(graph, weights, edge_labels, edge_labels); // removed to increase speed
 
  t.stop();
  double energy = 0;
  for(size_type v = 0; v < graph.numberOfEdges(); ++v) {
    energy +=(edge_labels[v])*weights[v];
  }
  std::cout<<"energy "<<energy<<std::endl;
  std::vector<size_t> vertex_labels(graph.numberOfVertices());

  // print number of clusters
  std::set<size_t> unique_labels(vertex_labels.begin(), vertex_labels.end());
  size_t number_of_clusters = unique_labels.size();

  std::cout << "Number of clusters: " << number_of_clusters << std::endl;
  
  
  edgeToVertexLabels(graph, edge_labels, vertex_labels);
  std::cout << "saving multicut problem to file: " << parameters.outFileName_ << std::endl;
  auto file = andres::graph::hdf5::createFile(parameters.outFileName_);
  andres::graph::hdf5::save(file, "labels", { vertex_labels.size() }, vertex_labels.data());
  andres::graph::hdf5::save(file, "energy-value", energy);
  andres::graph::hdf5::save(file, "running-time", t.get_elapsed_seconds());
  andres::graph::hdf5::closeFile(file);

}


int main(int argc, char** argv) {
  Parameters parameters;
  parseCommandLine(argc, argv, parameters);
  andres::graph::Graph<> graph;
  std::vector<double> weights;
  loadProblem(parameters, graph, weights);
  solveProblem(parameters,graph,weights);
  return 0;
}
