#include "../core/global.h"
#include "../core/config_parser.h"
#include "../core/commontypes.h"
#include "../core/timer.h"
#include "../core/makedir.h"
#include "../command/commandline.h"
#include "../main.h"

#ifdef USE_OPENCL_BACKEND
#include "../program/setup.h"
#include "../neuralnet/opencltuner.h"
#elif defined(USE_VULKAN_BACKEND)
#include "../program/setup.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/vulkantuner.h"
#endif

using namespace std;

int MainCmds::tuner(const vector<string>& args) {
#if !defined(USE_OPENCL_BACKEND) && !defined(USE_VULKAN_BACKEND)
  cout << "Currently this command only does anything for the OpenCL version of KataGo" << endl;
  (void)args;
  return 0;
#elif defined(USE_VULKAN_BACKEND)
  ConfigParser cfg;
  string modelFile;
  string outputFileFromArg;
  string gpuIdxsStr;
  vector<int> gpuIdxs;
  int nnXLen;
  int nnYLen;
  try {
    KataGoCommandLine cmd("Tune Vulkan parameters.");
    cmd.addConfigFileArg(KataGoCommandLine::defaultGtpConfigFileName(),"gtp_example.cfg");
    cmd.addModelFileArg();
    TCLAP::ValueArg<string> outputFileArg("","output","Filename to output tuning configuration to",false,string(),"FILE");
    TCLAP::ValueArg<string> gpuIdxsArg("","gpus","Specific GPU/device number(s) to tune, comma-separated (default all)",false,string(),"GPUS");
    TCLAP::ValueArg<int> nnXLenArg("","xsize","Width of board to tune for",false,NNPos::MAX_BOARD_LEN,"INT");
    TCLAP::ValueArg<int> nnYLenArg("","ysize","Height of board to tune for",false,NNPos::MAX_BOARD_LEN,"INT");
    cmd.setShortUsageArgLimit();
    cmd.addOverrideConfigArg();
    cmd.add(outputFileArg);
    cmd.add(gpuIdxsArg);
    cmd.add(nnXLenArg);
    cmd.add(nnYLenArg);
    cmd.parseArgs(args);
    modelFile = cmd.getModelFile();
    outputFileFromArg = outputFileArg.getValue();
    gpuIdxsStr = gpuIdxsArg.getValue();
    nnXLen = nnXLenArg.getValue();
    nnYLen = nnYLenArg.getValue();
    if(!gpuIdxsStr.empty()) {
      vector<string> pieces = Global::split(gpuIdxsStr,',');
      for(const string& piece: pieces) {
        int parsed;
        if(!Global::tryStringToInt(Global::trim(piece),parsed) || parsed < 0) {
          cerr << "Error: Could not parse -gpus as a comma-separated list of nonnegative integers" << endl;
          return 1;
        }
        if(contains(gpuIdxs,parsed)) {
          cerr << "Error: Duplicate GPU index: " << parsed << endl;
          return 1;
        }
        gpuIdxs.push_back(parsed);
      }
    }
    cmd.getConfigAllowEmpty(cfg);
  }
  catch(TCLAP::ArgException& e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  const string homeDataDirOverride = Setup::loadHomeDataDirOverride(cfg);
  Logger logger(&cfg,true);
  ModelDesc modelDesc;
  ModelDesc::loadFromFileMaybeGZipped(modelFile,modelDesc,"");
  if(modelDesc.modelVersion > NNModelVersion::latestModelVersionImplemented)
    throw StringError("Vulkan tuner does not support this model version");
  VulkanTuner::ModelInfoForTuning modelInfo = VulkanTuner::ModelInfoForTuning::ofDesc(modelDesc);

  VkInstance instance = vk_helper::createVulkanInstance();
  vector<VulkanDeviceInfo> deviceInfos = vk_helper::enumerateVulkanDevices(instance,&logger);
  if(gpuIdxs.empty()) {
    for(size_t i = 0; i < deviceInfos.size(); i++)
      gpuIdxs.push_back(static_cast<int>(i));
  }
  for(int gpuIdx: gpuIdxs) {
    if(gpuIdx < 0 || static_cast<size_t>(gpuIdx) >= deviceInfos.size())
      throw StringError("Requested Vulkan GPU index is out of range: " + Global::intToString(gpuIdx));
    VulkanDeviceInfo deviceInfo = deviceInfos[gpuIdx];
    VulkanDevice* vulkanDevice = nullptr;
    try {
      string outputFile = outputFileFromArg;
      if(outputFile.empty()) {
        outputFile = VulkanTuner::defaultDirectory(true,homeDataDirOverride) + "/" +
          VulkanTuner::defaultFileName(deviceInfo.deviceName,nnXLen,nnYLen,modelInfo);
      }

      vector<const char*> requiredExtensions;
      const VulkanParams hardwareParams = VulkanTuner::getHardwareParams(deviceInfo);
      const bool canUseFP16Storage = hardwareParams.canUseFP16Storage;
      const bool canUseFP16Compute = hardwareParams.canUseFP16Compute;
      const bool canUseCooperativeMatrix = hardwareParams.canUseCooperativeMatrix;
      const bool canUseSubgroup = hardwareParams.canUseSubgroup;

      if(canUseFP16Compute)
        requiredExtensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
      if(
        canUseFP16Storage &&
        VK_VERSION_MAJOR(deviceInfo.properties.apiVersion) == 1 &&
        VK_VERSION_MINOR(deviceInfo.properties.apiVersion) < 1
      )
        requiredExtensions.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
#if defined(VK_KHR_cooperative_matrix)
      if(canUseCooperativeMatrix)
        requiredExtensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#endif

      vulkanDevice = vk_helper::createVulkanDevice(instance, deviceInfo, requiredExtensions, &logger);

      VulkanTuneParams tunedParams;
      tunedParams.vulkan.canUseFP16Storage = canUseFP16Storage;
      tunedParams.vulkan.canUseFP16Compute = canUseFP16Compute;
      tunedParams.vulkan.canUseCooperativeMatrix = canUseCooperativeMatrix;
      tunedParams.vulkan.canUseSubgroup = canUseSubgroup;
      VulkanTuner::tune(
        vulkanDevice,
        VulkanTuner::DEFAULT_BATCH_SIZE,
        nnXLen,
        nnYLen,
        modelInfo,
        true,
        &logger,
        tunedParams
      );
      VulkanTuneParams::save(outputFile,tunedParams);
      logger.write("Completed full Vulkan tuning and saved results to: " + outputFile);
      delete vulkanDevice;
      vulkanDevice = nullptr;
    }
    catch(...) {
      delete vulkanDevice;
      vkDestroyInstance(instance,nullptr);
      throw;
    }
  }
  vkDestroyInstance(instance,nullptr);
  return 0;
#else

  ConfigParser cfg;
  string modelFile;
  string outputFileFromArg;
  string gpuIdxsStr;
  vector<int> gpuIdxs;
  int nnXLen;
  int nnYLen;
  string testFP16Str;
  string testFP16StorageStr;
  string testFP16ComputeStr;
  string testFP16TensorCoresStr;
  enabled_t testFP16Mode;
  enabled_t testFP16StorageMode;
  enabled_t testFP16ComputeMode;
  enabled_t testFP16TensorCoresMode;
  int batchSize;
  bool full;
  bool verboseErrors;
  bool verboseTuner;
  try {
    KataGoCommandLine cmd("Perform GPU tuning for OpenCL.");
    cmd.addConfigFileArg(KataGoCommandLine::defaultGtpConfigFileName(),"gtp_example.cfg");
    cmd.addModelFileArg();

    TCLAP::ValueArg<string> outputFileArg("","output","Filename to output tuning configration to",false,string(),"FILE");
    TCLAP::ValueArg<string> gpuIdxsArg("","gpus","Specific GPU/device number(s) to tune, comma-separated (default all)",false,string(),"GPUS");
    TCLAP::ValueArg<int> nnXLenArg("","xsize","Width of board to tune for",false,OpenCLTuner::DEFAULT_X_SIZE,"INT");
    TCLAP::ValueArg<int> nnYLenArg("","ysize","Height of board to tune for",false,OpenCLTuner::DEFAULT_Y_SIZE,"INT");
    TCLAP::ValueArg<string> testFP16Arg("","testFP16","Test FP16? true|false|auto (default auto)",false,"auto","BOOL_OR_AUTO");
    TCLAP::ValueArg<string> testFP16StorageArg("","testFP16Storage","Test FP16 storage? true|false|auto (default auto)",false,"auto","BOOL_OR_AUTO");
    TCLAP::ValueArg<string> testFP16ComputeArg("","testFP16Compute","Test FP16 compute? true|false|auto (default auto)",false,"auto","BOOL_OR_AUTO");
    TCLAP::ValueArg<string> testFP16TensorCoresArg("","testFP16TensorCores","Test FP16 tensor cores? true|false|auto (default auto)",false,"auto","BOOL_OR_AUTO");
    TCLAP::ValueArg<int> batchSizeArg("","batchsize","Batch size to tune for",false,OpenCLTuner::DEFAULT_BATCH_SIZE,"INT");
    TCLAP::SwitchArg fullArg("","full","Test more possible configurations");
    TCLAP::SwitchArg verboseErrorsArg("","verboseErrors","Verbosely print out errors for configurations that fail");
    TCLAP::SwitchArg verboseTunerArg("","verboseTuner","Verbosely print out tuner results even if they don't improve the best");

    cmd.setShortUsageArgLimit();
    cmd.addOverrideConfigArg();

    cmd.add(outputFileArg);
    cmd.add(gpuIdxsArg);
    cmd.add(nnXLenArg);
    cmd.add(nnYLenArg);
    cmd.add(testFP16Arg);
    cmd.add(testFP16StorageArg);
    cmd.add(testFP16ComputeArg);
    cmd.add(testFP16TensorCoresArg);
    cmd.add(batchSizeArg);
    cmd.add(fullArg);
    cmd.add(verboseErrorsArg);
    cmd.add(verboseTunerArg);
    cmd.parseArgs(args);

    modelFile = cmd.getModelFile();
    outputFileFromArg = outputFileArg.getValue();
    gpuIdxsStr = gpuIdxsArg.getValue();
    nnXLen = nnXLenArg.getValue();
    nnYLen = nnYLenArg.getValue();
    testFP16Str = testFP16Arg.getValue();
    testFP16StorageStr = testFP16StorageArg.getValue();
    testFP16ComputeStr = testFP16ComputeArg.getValue();
    testFP16TensorCoresStr = testFP16TensorCoresArg.getValue();
    batchSize = batchSizeArg.getValue();
    full = fullArg.getValue();
    verboseErrors = verboseErrorsArg.getValue();
    verboseTuner = verboseTunerArg.getValue();

    if(!enabled_t::tryParse(testFP16Str,testFP16Mode)) {
      cerr << "Error: Could not parse -testFP16 as bool or auto: " << testFP16Str << endl;
      return 1;
    }
    if(!enabled_t::tryParse(testFP16StorageStr,testFP16StorageMode)) {
      cerr << "Error: Could not parse -testFP16Storage as bool or auto: " << testFP16StorageStr << endl;
      return 1;
    }
    if(!enabled_t::tryParse(testFP16ComputeStr,testFP16ComputeMode)) {
      cerr << "Error: Could not parse -testFP16Compute as bool or auto: " << testFP16ComputeStr << endl;
      return 1;
    }
    if(!enabled_t::tryParse(testFP16TensorCoresStr,testFP16TensorCoresMode)) {
      cerr << "Error: Could not parse -testFP16TensorCores as bool or auto: " << testFP16TensorCoresStr << endl;
      return 1;
    }

    if(gpuIdxsStr.size() > 0) {
      vector<string> pieces = Global::split(gpuIdxsStr,',');
      int parsed;
      for(int i = 0; i<pieces.size(); i++) {
        bool suc = Global::tryStringToInt(Global::trim(pieces[i]),parsed);
        if(!suc) {
          cerr << "Error: Could not parse -gpus as a comma-separated integer list: " << gpuIdxsStr << endl;
          return 1;
        }
        if(parsed < 0) {
          cerr << "Error: Provided negative value for -gpus: " << parsed << endl;
          return 1;
        }
        if(contains(gpuIdxs,parsed)) {
          cerr << "Error: Provided duplicate value for -gpus: " << parsed << endl;
          return 1;
        }
        gpuIdxs.push_back(parsed);
      }
    }

    cmd.getConfigAllowEmpty(cfg);
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  string homeDataDirOverride = Setup::loadHomeDataDirOverride(cfg);

  const bool logToStdoutDefault = true;
  Logger logger(&cfg, logToStdoutDefault);

  logger.write("Loading model...");
  ModelDesc modelDesc;
  string expectedSha256 = "";
  ModelDesc::loadFromFileMaybeGZipped(modelFile, modelDesc, expectedSha256);
  OpenCLTuner::ModelInfoForTuning modelInfo = OpenCLTuner::ModelInfoForTuning::ofDesc(&modelDesc);

  logger.write("Querying system devices...");
  vector<DeviceInfo> allDeviceInfos = DeviceInfo::getAllDeviceInfosOnSystem(&logger);

  //If none provided, by default tune everything
  if(gpuIdxs.size() == 0) {
    for(int i = 0; i<allDeviceInfos.size(); i++) {
      gpuIdxs.push_back(allDeviceInfos[i].gpuIdx);
    }
  }

  //Each GPU model is tuned separately, but -output names a single file, and openclTunerFile uses a single file for
  //all GPUs. So with -output, tuning a second model would start from and then overwrite the first model's results.
  if(outputFileFromArg != "") {
    set<string> gpuNames;
    for(int gpuIdx: gpuIdxs) {
      for(const DeviceInfo& info: allDeviceInfos) {
        if(info.gpuIdx == gpuIdx)
          gpuNames.insert(info.name);
      }
    }
    if(gpuNames.size() > 1) {
      cerr << "Error: -output can only be used when tuning GPUs of a single model, but the GPUs to tune include: "
           << Global::concat(gpuNames, ", ") << endl;
      cerr << "Use -gpus to select GPUs of one model, or omit -output to save each model's results to its own default file." << endl;
      return 1;
    }
  }

  logger.write("Tuner starting...");

  //Avoid tuning a gpu with the same name more than once
  set<string> alreadyTunedNames;

  for(int i = 0; i < gpuIdxs.size(); i++) {
    int gpuIdx = gpuIdxs[i];

    bool enableProfiling = true;
    DevicesContext devicesContext(allDeviceInfos, {gpuIdx}, &logger, enableProfiling);

    cout << "==============================================================================" << endl;
    const InitializedDevice* device = devicesContext.findGpuExn(gpuIdx);
    if(contains(alreadyTunedNames, device->info.name)) {
      cout << "Skipping tuning " << gpuIdx << " due to same name as an earlier tuned GPU: " << device->info.name << endl;
      continue;
    }
    alreadyTunedNames.insert(device->info.name);
    cout << "Tuning device " << gpuIdx << ": " << device->info.name << endl;

    string outputFile;
    if(outputFileFromArg == "") {
      string dir = OpenCLTuner::defaultDirectory(true,homeDataDirOverride);
      outputFile = dir + "/" + OpenCLTuner::defaultFileName(device->info.name, nnXLen, nnYLen, modelInfo);
    }
    else {
      outputFile = outputFileFromArg;
    }

    OpenCLTuneParams initialParams;
    try {
      OpenCLTuneParams loadedParams = OpenCLTuneParams::load(outputFile);
      initialParams = loadedParams;
      cout << "Starting from existing parameters in: " + outputFile << endl;
    }
    catch(const StringError& e) {
      (void)e;
      cout << "File does not already exist or unable to parse parameters in: " + outputFile << endl;
      cout << "Starting fresh tuning, saving results to " << outputFile << endl;
    }

    OpenCLTuneParams results;
    OpenCLTuner::tune(
      initialParams,
      allDeviceInfos,
      devicesContext,
      gpuIdx,
      batchSize,
      nnXLen,
      nnYLen,
      testFP16Mode,
      testFP16StorageMode,
      testFP16ComputeMode,
      testFP16TensorCoresMode,
      modelInfo,
      full,
      OpenCLTuner::DEFAULT_WINOGRAD_3X3_TILE_SIZE,
      &logger,
      cout,
      verboseErrors,
      verboseTuner,
      results
    );

    OpenCLTuneParams::save(outputFile, results);
    cout << "Done, results saved to " << outputFile << endl;
  }

  return 0;

#endif
}
