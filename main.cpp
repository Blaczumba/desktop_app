#include <memory>
#include <print>

#include "bejzak_engine/common/util/engine_exception.h"
#include "bejzak_engine/vulkan/wrapper/util/check.h"
#include "bejzak_engine/common/file/standard_file_loader.h"
#include "bejzak_engine/vulkan/graphics_context/presentation_plugin.h"
#include "bejzak_engine/vulkan/graphics_context/graphics_plugin.h"
#include "bejzak_engine/presentation/native_swapchain_presentation.h"
#include "bejzak_engine/common/window/window_glfw.h"
#include "bejzak_engine/engine/simulation.h"
#include "bejzak_engine/engine/input_manager.h"
#include "bejzak_engine/engine/frame_composer_default.h"
#include "bejzak_engine/engine/system.h"

int main() {
	try {
		engine::System system(std::make_unique<StandardFileLoader>());
		auto window = std::make_shared<WindowGlfw>("BejzakEngine", 1920, 1080, false);
		std::unique_ptr<presentation::GraphicsPlugin> graphicsPlugin = vlkn::GraphicsPlugin::create(window);
		presentation::NativeSwapchainPresentation presentation(system, std::move(graphicsPlugin));
		engine::InputManager inputManager(presentation);
		inputManager.setMouseKeyboardManager(window->createMouseKeyboardManager());
		engine::FrameComposerDefault frameComposer(presentation.getPresentationGraphicsCommunicationLayer(), inputManager);
		engine::Simulation simulation(*window, presentation, frameComposer, inputManager);
		simulation.run();
	}
	catch (const VkException& vkException) {
		std::println("Vulkan exception occured with message: {} and VkResult code: {}", vkException.what(), static_cast<std::int32_t>(vkException.getResult()));
	}
	catch (const EngineException& engineException) {
		std::println("Vulkan exception occured with message: {}. \n", engineException.what());
	}

	return EXIT_SUCCESS;
}