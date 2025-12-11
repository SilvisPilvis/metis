use dotenvy::dotenv;
use io::{stdin, stdout};
use openai_api_rs::v1::{
    api::OpenAIClient,
    chat_completion::{
        self, ChatCompletionMessage, ChatCompletionRequest, Content, MessageRole, Tool,
    },
    types,
};
use reqwest;
use scraper::{Html, Selector};
use serde::{Deserialize, Serialize};

use std::collections::HashMap;
use std::io::{self, Write};

#[derive(Serialize, Deserialize, Debug)]
struct Query {
    query: String,
    number_of_results: usize,
    results: Vec<QueryResult>,
    answers: Vec<serde_json::Value>,
    corrections: Vec<serde_json::Value>,
    infoboxes: Vec<serde_json::Value>,
    suggestions: Vec<serde_json::Value>,
    unresponsive_engines: Vec<(String, String)>,
}

#[derive(Serialize, Deserialize, Debug)]
struct QueryResult {
    template: String,
    url: String,
    title: String,
    content: String,
    #[serde(rename = "publishedDate")]
    published_date: Option<String>,
    thumbnail: String,
    engine: String,
    parsed_url: Vec<String>,
    img_src: String,
    #[serde(default)]
    priority: String,
    engines: Vec<String>,
    positions: Vec<usize>,
    score: f64,
    category: String,
}

#[derive(Serialize, Deserialize, Debug)]
struct EnrichedSearchResult {
    url: String,
    title: String,
    snippet: String,
    scraped_content: String,
}

#[derive(Serialize, Deserialize, Debug)]
struct EnrichedQuery {
    query: String,
    enriched_results: Vec<EnrichedSearchResult>,
}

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

    // let model = "zai-org/GLM-4.6:novita";
    let model = std::env::var("MODEL").expect("MODEL not set");
    println!("Using model: {}", model);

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
                        // Add the assistant's message with tool calls to history
                        messages.push(ChatCompletionMessage {
                            role: MessageRole::assistant,
                            content: choice
                                .message
                                .content
                                .as_ref()
                                .map(|s| Content::Text(s.clone()))
                                .unwrap_or(Content::Text(String::new())),
                            name: None,
                            tool_calls: Some(tool_calls.clone()),
                            tool_call_id: None,
                        });

                        // Handle tool calls
                        for tool_call in tool_calls {
                            if let Some(name) = &tool_call.function.name {
                                match name.as_str() {
                                    "web_search" => {
                                        // Parse the arguments from the tool call
                                        if let Some(arguments) = &tool_call.function.arguments {
                                            match serde_json::from_str::<serde_json::Value>(
                                                arguments,
                                            ) {
                                                Ok(args) => {
                                                    if let Some(query) =
                                                        args.get("query").and_then(|q| q.as_str())
                                                    {
                                                        println!("Searching for: {}", query);
                                                        match web_search(query, 3).await {
                                                            Ok(enriched_results) => {
                                                                println!(
                                                                    "Found and scraped {} results",
                                                                    enriched_results
                                                                        .enriched_results
                                                                        .len()
                                                                );
                                                                // Add the tool response to messages
                                                                messages.push(
                                                                    ChatCompletionMessage {
                                                                        role: MessageRole::tool,
                                                                        content: Content::Text(
                                                                            serde_json::to_string(
                                                                                &enriched_results,
                                                                            )
                                                                            .unwrap(),
                                                                        ),
                                                                        name: None,
                                                                        tool_calls: None,
                                                                        tool_call_id: Some(
                                                                            tool_call.id.clone(),
                                                                        ),
                                                                    },
                                                                );
                                                            }
                                                            Err(e) => {
                                                                println!("Search error: {}", e)
                                                            }
                                                        }
                                                    } else {
                                                        println!(
                                                            "No query parameter found in arguments"
                                                        );
                                                    }
                                                }
                                                Err(e) => {
                                                    println!("Failed to parse arguments: {}", e)
                                                }
                                            }
                                        }
                                    }
                                    _ => {
                                        // Handle unknown functions
                                        println!("Unknown function call: {}", name);
                                    }
                                }
                            }
                        }

                        // Make another API call with the tool results to get the final response
                        let follow_up_req =
                            ChatCompletionRequest::new(model.to_string(), messages.clone())
                                .tools(tools.clone())
                                .tool_choice(chat_completion::ToolChoiceType::Auto);

                        match client.chat_completion(follow_up_req).await {
                            Ok(follow_up_result) => {
                                if let Some(follow_up_choice) = follow_up_result.choices.first() {
                                    if let Some(message) = follow_up_choice.message.content.as_ref()
                                    {
                                        println!("Comp: {}", message);
                                        messages.push(ChatCompletionMessage {
                                            role: MessageRole::assistant,
                                            content: Content::Text(message.to_string()),
                                            name: None,
                                            tool_calls: None,
                                            tool_call_id: None,
                                        });
                                    }
                                }
                            }
                            Err(e) => println!("Error getting follow-up response: {}", e),
                        }
                    } else if let Some(message) = choice.message.content.as_ref() {
                        // If no tool calls, print the message
                        if message.is_empty() {
                            println!("No content");
                        } else {
                            println!("Res: {}", message);
                        }

                        messages.push(ChatCompletionMessage {
                            role: MessageRole::assistant,
                            content: Content::Text(message.to_string()),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        });
                    }
                }
            }
            Err(e) => println!("Error getting completion response: {}", e),
        }
    }
}

async fn web_search(query: &str, top_n: usize) -> Result<EnrichedQuery, String> {
    let search_api: String =
        std::env::var("SEARCH_API").expect("Couldn't get search api url from .env file");

    let client = reqwest::Client::new();

    // Get search results
    let search_response = match client.get(format!("{}{}", search_api, query)).send().await {
        Ok(response) => match response.json::<Query>().await {
            Ok(content) => content,
            Err(e) => return Err(format!("Failed to parse search response: {}", e)),
        },
        Err(e) => return Err(format!("Failed to send search request: {}", e)),
    };

    // Take top N results
    let top_results: Vec<&QueryResult> = search_response.results.iter().take(top_n).collect();

    let mut enriched_results = Vec::new();

    // Visit each URL and scrape content
    for result in top_results {
        println!("Scraping: {}", result.url);

        match scrape_url(&client, &result.url).await {
            Ok(scraped_content) => {
                enriched_results.push(EnrichedSearchResult {
                    url: result.url.clone(),
                    title: result.title.clone(),
                    snippet: result.content.clone(),
                    scraped_content,
                });
            }
            Err(e) => {
                println!("Failed to scrape {}: {}", result.url, e);
                // Still include the result with empty scraped content
                enriched_results.push(EnrichedSearchResult {
                    url: result.url.clone(),
                    title: result.title.clone(),
                    snippet: result.content.clone(),
                    scraped_content: String::from("Failed to scrape content"),
                });
            }
        }
    }

    Ok(EnrichedQuery {
        query: query.to_string(),
        enriched_results,
    })
}

async fn scrape_url(client: &reqwest::Client, url: &str) -> Result<String, String> {
    // Fetch the HTML content
    let html = match client.get(url).send().await {
        Ok(response) => match response.text().await {
            Ok(text) => text,
            Err(e) => return Err(format!("Failed to get response text: {}", e)),
        },
        Err(e) => return Err(format!("Failed to fetch URL: {}", e)),
    };

    // Parse HTML and extract text content
    let document = Html::parse_document(&html);

    // Remove script and style elements
    let body_selector = Selector::parse("body").unwrap();

    let mut text_content = String::new();

    if let Some(body) = document.select(&body_selector).next() {
        // Get all text nodes, filtering out scripts and styles
        for element in
            body.select(&Selector::parse("p, h1, h2, h3, h4, h5, h6, li, td, th, div").unwrap())
        {
            let text = element.text().collect::<Vec<_>>().join(" ");
            let trimmed = text.trim();
            if !trimmed.is_empty() && trimmed.len() > 20 {
                text_content.push_str(trimmed);
                text_content.push_str("\n\n");
            }
        }
    }

    // Limit content length to avoid overwhelming the context
    if text_content.len() > 5000 {
        text_content.truncate(5000);
        text_content.push_str("... (truncated)");
    }

    if text_content.trim().is_empty() {
        return Err("No text content found".to_string());
    }

    Ok(text_content)
}
