#include <cstdint>
#include <cstdlib>
#include <memory>
#include <print>

#include "bejzak_engine/common/util/engine_exception.h"
#include "bejzak_engine/graphics/rendering_context.h"
#include "bejzak_engine/graphics/vulkan/wrapper/util/check.h"
#include "bejzak_engine/platform/file_loader/standard_file_loader.h"
#include "bejzak_engine/graphics/vulkan/graphics_context/presentation_plugin.h"
#include "bejzak_engine/graphics/vulkan/graphics_context/graphics_context.h"
#include "bejzak_engine/presentation/native_swapchain_presentation.h"
#include "bejzak_engine/platform/window/window_glfw.h"
#include "bejzak_engine/engine/simulation.h"
#include "bejzak_engine/engine/input_manager.h"
#include "bejzak_engine/engine/frame_composer_default.h"
#include "bejzak_engine/platform/system.h"
#include "bejzak_engine/platform/events_manager/events_manager_glfw.h"

int main() {
	try {
		auto window = platform::WindowGlfw::create("Bejzak2", 1920, 1080, false).value();
		platform::StandardFileLoader fileLoader;
		platform::System system(fileLoader);
		// The order of the declarations matters: each object may refer to the ones declared before it.
		graphics::vulkan::GraphicsContext graphicsContext(window);
		graphics::vulkan::PresentationPlugin presentationPlugin = graphicsContext.createPresentationPlugin(window);
		presentation::NativeSwapchainPresentation presentation(system, presentationPlugin);
		engine::InputManager inputManager;
		inputManager.setMouseKeyboardManager(window.createMouseKeyboardManager());
		engine::FrameComposerDefault frameComposer(presentation.getPresentationGraphicsCommunicationLayer(), inputManager);
		platform::EventsManagerGlfw eventsManager(window);
		std::unique_ptr<graphics::RenderingContext> renderingContext = graphicsContext.createRenderingContext(system,
			presentation.getPresentationGraphicsCommunicationLayer(), presentationPlugin);
		engine::Simulation simulation(window, eventsManager, *renderingContext, presentation, frameComposer, inputManager);
		simulation.run();
	}
	catch (const graphics::vulkan::VkException& vkException) {
		std::println("Vulkan exception occured with message: {} and VkResult code: {}", vkException.what(), static_cast<std::int32_t>(vkException.getResult()));
	}
	catch (const EngineException& engineException) {
		std::println("Vulkan exception occured with message: {}. \n", engineException.what());
	}

	return EXIT_SUCCESS;
}