use dotenvy::dotenv;
use io::{stdin, stdout};
use openai_api_rs::v1::{
    api::OpenAIClient,
    chat_completion::{
        self, ChatCompletionMessage, ChatCompletionRequest, Content, MessageRole, Tool,
        ToolCallFunction, ToolType,
    },
    types,
};
use serde_json::json;
use std::collections::HashMap;
use std::io::{self, Write};

#[tokio::main]
async fn main() {
    dotenv().ok();

    let commands = HashMap::from([
        ("/h", "Display help information"),
        ("/q", "Quit the program"),
    ]);

    let base_url =
        std::env::var("HF_BASE_URL").unwrap_or("https://router.huggingface.co/v1".to_string());
    let token = std::env::var("HUGGINGFACE_TOKEN").expect("HUGGINGFACE_TOKEN not set");
    let mut client = OpenAIClient::builder()
        .with_endpoint(base_url)
        .with_api_key(token)
        .build()
        .expect("could not create OpenAI client");

    // Get model list from HuggingFace
    // Compare model list with models.
    // let model_list = s

    let model = "zai-org/GLM-4.6:novita";

    let mut properties = HashMap::new();
    properties.insert(
        "query".to_string(),
        Box::new(types::JSONSchemaDefine {
            schema_type: Some(types::JSONSchemaType::String),
            description: Some("The search query for the search engine".to_string()),
            ..Default::default()
        }),
    );

    // Define available tools
    let tools = vec![Tool {
        r#type: chat_completion::ToolType::Function,
        function: types::Function {
            name: "web_search".to_string(),
            description: Some("Search the web".to_string()),
            parameters: types::FunctionParameters {
                schema_type: types::JSONSchemaType::Object,
                properties: Some(properties),
                required: Some(vec![String::from("query")]),
            },
        },
    }];

    let mut messages: Vec<ChatCompletionMessage> = vec![];
    loop {
        print!("-> ");
        stdout().flush().unwrap(); // Ensure prompt is displayed before input
        let mut user_input = String::new();
        stdin()
            .read_line(&mut user_input)
            .expect("Failed to read input");
        let user_input = user_input.trim(); // Remove trailing newline

        // Handle message commands
        if user_input.starts_with('/') {
            match user_input {
                "/q" => break,
                "/h" => println!(
                    "{}",
                    commands
                        .get("/h")
                        .expect("Failed to get command description from command Hashmap.")
                ),
                _ => println!("Unknown command"),
            }
        } else {
            messages.push(ChatCompletionMessage {
                role: MessageRole::user,
                content: Content::Text(user_input.to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            });
        }

        let req = ChatCompletionRequest::new(model.to_string(), messages.clone())
            .tools(tools.clone())
            .tool_choice(chat_completion::ToolChoiceType::Auto); // Remove the clone

        let result = client.chat_completion(req).await;

        match result {
            Ok(result) => {
                // Get the first choice from the response
                if let Some(choice) = result.choices.first() {
                    // Check if there are tool calls
                    if let Some(tool_calls) = &choice.message.tool_calls {
                        // Handle tool calls
                        for tool_call in tool_calls {
                            if let Some(name) = &tool_call.function.name {
                                match name.as_str() {
                                    "web_search" => {
                                        // Handle first function
                                        // let tool_result = execute_tool(name, arguments)
                                    }
                                    _ => {
                                        // Handle unknown functions
                                        println!("Unknown function call: {}", name);
                                    }
                                }
                            }
                        }
                    } else if let Some(message) = choice.message.content.as_ref() {
                        // If no tool calls, print the message
                        println!("{}", message);
                    }
                }
            }
            Err(e) => println!("Error getting completion response: {}", e),
        }

        // Send the request and handle response
        // match client.chat_completion(req).await {
        //     Ok(response) => {
        //         if let Some(choice) = response.choices.first() {
        //             if let Some(content) = choice.message.content.as_ref() {
        //                 println!("{}", content);
        //                 messages.push(ChatCompletionMessage {
        //                     role: MessageRole::assistant,
        //                     content: Content::Text(content.to_string()),
        //                     name: None,
        //                     tool_calls: None,
        //                     tool_call_id: None,
        //                 });
        //             } else {
        //                 println!("No content received");
        //             }
        //         } else {
        //             println!("No response received");
        //         }
        //     }
        //     Err(e) => {
        //         println!("Error: {}", e);
        //     }
        // }
    }
}

// fn execute_tool(name: &str, arguments: &str) -> String {
//     match name {
//         "web_search" => {
//          X-Subscription-Token: <YOUR_API_KEY>
//         }
//         _ => "Unknown function".to_string(),
//     }
// }
